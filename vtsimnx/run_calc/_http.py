from __future__ import annotations

import gzip
import json
import threading
import time
from typing import Any

import requests

from vtsimnx._http_auth import API_KEY_HEADER, api_key_headers as _api_key_headers

# 標準の9と比べ、年間入力では圧縮後の大きさがほぼ同じで、時間は半分以下になる
_GZIP_LEVEL = 6
# 照会間隔の下限 [s] と、経過時間に対する割合。poll_interval が上限になる
_MIN_POLL_INTERVAL = 0.1
_POLL_ELAPSED_RATIO = 0.02


class RunCalcAPIError(RuntimeError):
    """
    シミュレーション API の HTTP エラーを、code/message/hint が読める形で伝える。
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: Any = None,
        response: requests.Response | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail
        self.response = response


class RunStopped(RunCalcAPIError):
    """呼び出し側が待つのをやめた。"""


def server_info(base_url: str, api_key: str | None) -> dict[str, Any]:
    """GET /version の内容。古いサーバーなどで読めなければ空の dict。接続できなければ例外。"""
    resp = requests.get(base_url.rstrip("/") + "/version", headers=_api_key_headers(api_key), timeout=10.0)
    try:
        body = resp.json() if resp.status_code == 200 else {}
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _format_http_error(resp: requests.Response, *, endpoint: str = "/runs") -> RunCalcAPIError:
    status = resp.status_code
    detail: Any = None
    try:
        body = resp.json()
        if isinstance(body, dict):
            # 新形式 {"error": {...}} を優先し、旧 {"detail": ...} も受理
            if isinstance(body.get("error"), dict):
                detail = body["error"]
            else:
                detail = body.get("detail", body)
        else:
            detail = body
    except Exception:
        detail = None

    if isinstance(detail, dict):
        parts: list[str] = []
        code = detail.get("code")
        if isinstance(code, str) and code:
            parts.append(f"[{code}]")
        message = detail.get("message")
        if isinstance(message, str) and message.strip():
            parts.append(message.strip())
        elif not parts:
            parts.append(str(detail))
        hint = detail.get("hint")
        if isinstance(hint, str) and hint.strip():
            parts.append(f"hint: {hint.strip()}")
        path = detail.get("path")
        if isinstance(path, list) and path:
            parts.append(f"path={path}")
        artifact_dir = detail.get("artifact_dir")
        if isinstance(artifact_dir, str) and artifact_dir:
            parts.append(f"artifact_dir={artifact_dir}")
        run_id = detail.get("run_id")
        if isinstance(run_id, str) and run_id:
            parts.append(f"run_id={run_id}")
        msg = " ".join(parts)
        log_tail = detail.get("log_tail")
        if isinstance(log_tail, str) and log_tail.strip():
            msg = f"{msg}\n--- log_tail ---\n{log_tail.strip()}"
    elif isinstance(detail, str) and detail.strip():
        msg = detail.strip()
    else:
        text = (resp.text or "").strip()
        msg = text[:800] if text else f"HTTP {status}"

    return RunCalcAPIError(
        f"{endpoint} failed with HTTP {status}: {msg}",
        status_code=status,
        detail=detail,
        response=resp,
    )


def _post_json(
    url: str,
    *,
    payload: dict[str, Any],
    compress_request: bool,
    timeout: float,
    api_key: str | None = None,
) -> tuple[requests.Response, dict[str, Any]]:
    """POST JSON（任意 gzip）し、(response, timing_profile) を返す。"""
    auth_headers = _api_key_headers(api_key)
    req_raw: bytes | None = None
    req_gz: bytes | None = None
    t_serialize_ms = 0.0
    t_gzip_ms = 0.0
    t_http_ms = 0.0

    if compress_request:
        t0 = time.perf_counter()
        req_raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        t1 = time.perf_counter()
        req_gz = gzip.compress(req_raw, compresslevel=_GZIP_LEVEL)
        t2 = time.perf_counter()
        t_serialize_ms = (t1 - t0) * 1000.0
        t_gzip_ms = (t2 - t1) * 1000.0

        t3 = time.perf_counter()
        resp = requests.post(
            url,
            data=req_gz,
            headers={
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
                "Accept": "application/json",
                **auth_headers,
            },
            timeout=timeout,
        )
        t4 = time.perf_counter()
        t_http_ms = (t4 - t3) * 1000.0
    else:
        t0 = time.perf_counter()
        req_raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        t1 = time.perf_counter()
        t_serialize_ms = (t1 - t0) * 1000.0

        t3 = time.perf_counter()
        resp = requests.post(url, json=payload, headers=auth_headers or None, timeout=timeout)
        t4 = time.perf_counter()
        t_http_ms = (t4 - t3) * 1000.0

    profile = {
        "request_serialize_ms": t_serialize_ms,
        "request_gzip_ms": t_gzip_ms,
        "http_roundtrip_ms": t_http_ms,
        "request_payload_bytes_raw": len(req_raw) if req_raw is not None else 0,
        "request_payload_bytes_sent": len(req_gz) if req_gz is not None else (len(req_raw) if req_raw is not None else 0),
        "response_bytes": len(resp.content),
        "compress_request": bool(compress_request),
    }
    return resp, profile


def _post_run(
    base_url: str,
    *,
    payload: dict[str, Any],
    compress_request: bool,
    timeout: float,
    api_key: str | None = None,
    profile_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    同期 POST /run を叩いて JSON(dict) を返す。HTTPエラーは例外。
    """
    url = base_url.rstrip("/") + "/run"
    resp, profile = _post_json(
        url,
        payload=payload,
        compress_request=compress_request,
        timeout=timeout,
        api_key=api_key,
    )

    if resp.status_code >= 400:
        raise _format_http_error(resp, endpoint="/run")

    t5 = time.perf_counter()
    out = resp.json()
    t6 = time.perf_counter()

    if not isinstance(out, dict):
        raise TypeError(f"/run response.json() must be dict, got {type(out).__name__}")

    if profile_out is not None:
        profile_out.clear()
        profile_out.update(profile)
        profile_out["response_json_decode_ms"] = (t6 - t5) * 1000.0
    return out


def _submit_and_wait(
    base_url: str,
    *,
    payload: dict[str, Any],
    compress_request: bool,
    timeout: float,
    api_key: str | None = None,
    poll_interval: float = 1.0,
    profile_out: dict[str, Any] | None = None,
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    """
    POST /runs → GET /runs/{id} ポーリング → GET /runs/{id}/result。
    timeout はポーリング打ち切り時間（秒）。stop が立ったら、この呼び出しで作った計算を取り消す。
    """
    root = base_url.rstrip("/")
    auth_headers = _api_key_headers(api_key)
    poll_interval = max(0.05, float(poll_interval))
    deadline = time.perf_counter() + float(timeout)

    if stop is not None and stop.is_set():
        raise RunStopped("stopped before the run was sent", status_code=None, detail={"code": "stopped"})
    resp, submit_profile = _post_json(
        root + "/runs",
        payload=payload,
        compress_request=compress_request,
        timeout=min(timeout, 60.0),
        api_key=api_key,
    )
    if resp.status_code >= 400:
        raise _format_http_error(resp, endpoint="/runs")

    submit_body = resp.json()
    if not isinstance(submit_body, dict):
        raise TypeError(f"/runs response.json() must be dict, got {type(submit_body).__name__}")
    run_id = submit_body.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise TypeError(f"/runs response missing run_id: {submit_body!r}")

    with requests.Session() as session:
        try:
            return _wait_for_run(root, run_id, session=session, auth_headers=auth_headers,
                                 deadline=deadline, timeout=timeout, poll_interval=poll_interval,
                                 initial_status=submit_body.get("status"), submit_profile=submit_profile,
                                 profile_out=profile_out, stop=stop)
        except RunStopped:
            # 200 は、同じ入力の計算がすでにあり、それを待っていたことを示す。ほかの利用者の計算は止めない
            if resp.status_code == 202:
                try:
                    session.delete(f"{root}/runs/{run_id}", headers=auth_headers, timeout=10.0)
                except requests.RequestException:
                    pass
            raise


def _run_http_error(resp: requests.Response, *, run_id: str, endpoint: str) -> RunCalcAPIError:
    error = _format_http_error(resp, endpoint=endpoint)
    detail = dict(error.detail) if isinstance(error.detail, dict) else {"message": error.detail}
    detail["run_id"] = run_id
    error.detail = detail
    return error


def _get_with_retry(session, url, *, headers, deadline, run_id):
    # Only idempotent GETs are retried. POST /runs is never repeated here.
    for attempt in range(4):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise RunCalcAPIError(f"Polling deadline exceeded (run_id={run_id})",
                                  detail={"code": "timeout", "run_id": run_id})
        try:
            response = session.get(url, headers=headers or None, timeout=min(remaining, 60.0))
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == 3:
                raise RunCalcAPIError(f"Run status connection failed (run_id={run_id}): {exc}",
                                      detail={"code": "connection_error", "run_id": run_id}) from exc
        else:
            if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                return response
            response.close()
        time.sleep(min(0.2 * 2**attempt, max(0.0, deadline - time.perf_counter())))
    raise AssertionError("unreachable retry state")


def wait_for_run(base_url: str, run_id: str, *, timeout: float = 3600.0,
                 api_key: str | None = None, poll_interval: float = 1.0,
                 profile_out: dict[str, Any] | None = None) -> dict[str, Any]:
    """Wait for an existing run and return its result envelope, without submitting it again.

    Temporary connection errors and HTTP 408/429/500/502/503/504 are retried up
    to three times per GET within the overall timeout. Exceptions retain run_id.
    """
    if not isinstance(run_id, str) or not run_id or not all(c.isalnum() or c in "-_" for c in run_id):
        raise ValueError("run_id must be a nonempty run identifier")
    with requests.Session() as session:
        return _wait_for_run(base_url.rstrip("/"), run_id, session=session,
                             auth_headers=_api_key_headers(api_key),
                             deadline=time.perf_counter()+float(timeout), timeout=timeout,
                             poll_interval=max(0.05, float(poll_interval)),
                             initial_status=None, submit_profile={}, profile_out=profile_out)


def _wait_for_run(root, run_id, *, session, auth_headers, deadline, timeout,
                  poll_interval, initial_status, submit_profile, profile_out, stop=None):
    poll_count = 0
    started = time.perf_counter()
    status_url = f"{root}/runs/{run_id}"
    result_url = f"{root}/runs/{run_id}/result"
    last_status = initial_status

    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise RunCalcAPIError(
                f"/runs polling timed out after {timeout}s (run_id={run_id}, last_status={last_status!r})",
                status_code=None,
                detail={"code": "timeout", "run_id": run_id, "status": last_status},
            )

        t_poll0 = time.perf_counter()
        status_resp = _get_with_retry(session, status_url, headers=auth_headers, deadline=deadline, run_id=run_id)
        t_poll1 = time.perf_counter()
        poll_count += 1
        if status_resp.status_code >= 400:
            raise _run_http_error(status_resp, run_id=run_id, endpoint=f"/runs/{run_id}")

        status_body = status_resp.json()
        if not isinstance(status_body, dict):
            raise TypeError(f"/runs/{{id}} response must be dict, got {type(status_body).__name__}")
        status = status_body.get("status")
        last_status = status

        if status == "succeeded":
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise RunCalcAPIError(
                    f"/runs polling timed out after {timeout}s (run_id={run_id}, last_status={last_status!r})",
                    status_code=None,
                    detail={"code": "timeout", "run_id": run_id, "status": last_status},
                )
            t_res0 = time.perf_counter()
            result_resp = _get_with_retry(session, result_url, headers=auth_headers, deadline=deadline, run_id=run_id)
            t_res1 = time.perf_counter()
            if result_resp.status_code >= 400:
                raise _run_http_error(result_resp, run_id=run_id, endpoint=f"/runs/{run_id}/result")
            out = result_resp.json()
            if not isinstance(out, dict):
                raise TypeError(f"/runs/{{id}}/result must be dict, got {type(out).__name__}")
            if profile_out is not None:
                profile_out.clear()
                profile_out.update(submit_profile)
                profile_out["poll_count"] = poll_count
                profile_out["last_poll_ms"] = (t_poll1 - t_poll0) * 1000.0
                profile_out["result_fetch_ms"] = (t_res1 - t_res0) * 1000.0
                profile_out["run_id"] = run_id
                profile_out["response_bytes"] = len(result_resp.content)
            return out

        if status in ("failed", "cancelled"):
            err = status_body.get("error") if isinstance(status_body.get("error"), dict) else {}
            code = err.get("code") if isinstance(err, dict) else None
            message = err.get("message") if isinstance(err, dict) else None
            parts = [f"run {status}"]
            if isinstance(code, str) and code:
                parts.insert(0, f"[{code}]")
            if isinstance(message, str) and message.strip():
                parts.append(message.strip())
            raise RunCalcAPIError(
                f"/runs/{run_id} {status}: {' '.join(parts)}",
                status_code=None,
                detail=status_body,
            )

        if status not in ("queued", "running", None):
            raise RunCalcAPIError(
                f"/runs/{run_id} unexpected status: {status!r}",
                detail=status_body,
            )

        now = time.perf_counter()
        interval = min(poll_interval, max(_MIN_POLL_INTERVAL, _POLL_ELAPSED_RATIO * (now - started)))
        sleep_for = min(interval, max(0.0, deadline - now))
        if sleep_for <= 0:
            raise RunCalcAPIError(
                f"/runs polling timed out after {timeout}s (run_id={run_id}, last_status={last_status!r})",
                status_code=None,
                detail={"code": "timeout", "run_id": run_id, "status": last_status},
            )
        if stop is None:
            time.sleep(sleep_for)
        elif stop.wait(sleep_for):
            raise RunStopped(f"stopped waiting for run {run_id}", status_code=None,
                             detail={"code": "stopped", "run_id": run_id})


__all__ = [
    "API_KEY_HEADER",
    "RunCalcAPIError",
    "_api_key_headers",
    "_post_run",
    "_submit_and_wait",
    "wait_for_run",
]
