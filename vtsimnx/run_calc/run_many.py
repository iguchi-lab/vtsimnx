"""複数の条件を並列に計算し、終わったものから返す。"""
from __future__ import annotations

import os
import threading
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from vtsimnx.run_calc._http import server_info
from vtsimnx.run_calc.run_calc import CalcRunResult, _make_result, _response_warnings, _send_and_wait

CaseConfig = Union[dict[str, Any], str, Path, Callable[[], Any]]
# サーバーの同時計算数が分からないときに、同時に投入する件数
_DEFAULT_PARALLEL = 2


@dataclass
class CaseResult:
    """1条件の結果。失敗した条件は result が None で、error に例外が入る。"""

    name: Any
    result: CalcRunResult | None = None
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def run_many(
    base_url: str,
    cases: Mapping[Any, CaseConfig] | Iterable[tuple[Any, CaseConfig]],
    *,
    parallel: int | None = None,
    timeout: float = 3600.0,
    raise_on_error: bool = False,
    api_key: str | None = None,
    poll_interval: float = 1.0,
    unknown_keys: str = "strip",
) -> Iterator[CaseResult]:
    """
    複数の条件を並列に計算し、終わった条件から順に ``CaseResult`` を返す。

    ある条件が失敗しても、ほかの条件は続ける。ループを途中で抜けると、残りの計算を取り消す。

    Parameters
    ----------
    cases:
        ``{名前: config}`` か、``(名前, config)`` の並び。名前は重複できない。
        config には ``run_calc`` と同じ dict・ファイルのほか、config を返す引数なしの関数を渡せる。
        関数は、その条件を投入する直前に1件ずつ呼ぶ。条件が多いときは、関数かジェネレータで渡すと、
        全条件の入力を同時にメモリへ置かずに済む。
    parallel:
        同時に投入する件数。既定は、サーバーの同時計算数（``VTSIMNX_MAX_WORKERS``）に、
        次に始める1件を加えた数。サーバーの同時計算数を超えた分は、サーバーで順番を待つ。
    timeout:
        1条件の打ち切り時間（秒）。サーバーで順番を待つ時間を含む。
    raise_on_error:
        ``CalcRunResult`` の系列・ログ取得の失敗を例外にする（``run_calc`` と同じ）。
        計算の失敗は、この指定によらず ``CaseResult.error`` に入る。
    """
    if parallel is not None and parallel < 1:
        raise ValueError(f"parallel must be >= 1, got {parallel!r}")
    if unknown_keys not in ("strip", "error"):
        raise ValueError(f"unknown_keys must be 'strip' or 'error', got {unknown_keys!r}")
    if api_key is None:
        api_key = os.getenv("VTSIMNX_API_KEY", "").strip() or None
    pairs = iter(cases.items() if isinstance(cases, Mapping) else cases)
    return _run_cases(base_url, pairs, parallel=parallel, raise_on_error=raise_on_error, api_key=api_key,
                      timeout=timeout, poll_interval=poll_interval, unknown_keys=unknown_keys)


def _run_cases(
    base_url: str, pairs: Iterator[tuple[Any, CaseConfig]], *, parallel: int | None,
    raise_on_error: bool, api_key: str | None, **options: Any,
) -> Iterator[CaseResult]:
    if parallel is None:
        workers = server_info(base_url, api_key).get("max_workers")
        parallel = workers + 1 if isinstance(workers, int) and workers > 0 else _DEFAULT_PARALLEL
    stop = threading.Event()

    def calculate(config: dict[str, Any] | str | Path) -> CalcRunResult:
        response, sent, profile, key = _send_and_wait(base_url, config, api_key=api_key, stop=stop, **options)
        # 結果を多数持ち続けても入力の時系列が残らないよう、日時の復元に使う計算条件だけを渡す
        return _make_result(response, base_url=base_url, config={"simulation": sent.get("simulation")},
                            api_key=key, raise_on_error=raise_on_error, client_profile=profile)

    executor = ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="vtsimnx-run-many")
    running: dict[Future[CalcRunResult], Any] = {}
    ready: deque[CaseResult] = deque()
    seen: set[Any] = set()

    def submit(name: Any, case: CaseConfig) -> None:
        if name in seen:
            raise ValueError(f"cases の名前が重複しています: {name!r}")
        seen.add(name)
        try:
            config = case() if callable(case) else case
        except Exception as error:
            ready.append(CaseResult(name, error=error))
            return
        running[executor.submit(calculate, config)] = name

    exhausted = False
    source_error: Exception | None = None
    try:
        while True:
            # 呼び出し側が結果を処理している間も計算が続くよう、返す前に空きを埋める
            while not exhausted and len(running) < parallel and len(ready) <= parallel:
                try:
                    submit(*_named(next(pairs)))
                except StopIteration:
                    exhausted = True
                except Exception as error:
                    # cases の誤り。投入済みの条件の結果を渡し終えてから知らせる
                    exhausted, source_error = True, error
            if ready:
                case = ready.popleft()
                for message in _response_warnings(case.result.output) if case.result else []:
                    warnings.warn(f"{case.name}: {message}", UserWarning, stacklevel=2)
                yield case
            elif running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                ready.extend(_collect(running.pop(future), future) for future in done)
            elif source_error is not None:
                raise source_error
            else:
                return
    finally:
        stop.set()
        executor.shutdown(wait=True, cancel_futures=True)


def _named(item: Any) -> tuple[Any, CaseConfig]:
    if not isinstance(item, tuple) or len(item) != 2:
        raise TypeError("cases は {名前: config} か (名前, config) の並びで渡してください。"
                        "名前のない config の並びには enumerate(...) を使えます")
    return item


def _collect(name: Any, future: Future[CalcRunResult]) -> CaseResult:
    error = future.exception()
    if error is None:
        return CaseResult(name, result=future.result())
    if isinstance(error, Exception):
        return CaseResult(name, error=error)
    raise error
