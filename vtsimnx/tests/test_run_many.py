"""run_many yields cases as they finish and keeps going after failures."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import vtsimnx as vt

module = sys.modules["vtsimnx.run_calc.run_many"]


@pytest.fixture
def server(monkeypatch):
    """Stands in for the server. Each config says when it finishes and whether it fails."""
    state = {"active": 0, "peak": 0, "started": [], "lock": threading.Lock(), "info": {"max_workers": 2}}

    def send(base_url, config, *, api_key, stop, **options):
        with state["lock"]:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["started"].append(config["id"])
        try:
            if "wait" in config:
                assert config["wait"].wait(5)
            if config.get("fail"):
                raise vt.RunCalcAPIError("solver failed")
            response = {"result": {"status": "ok", "artifact_dir": f"run-{config['id']}",
                                   "result_files": {"schema": "schema.json"}},
                        "warnings": config.get("warnings", [])}
            return response, {"simulation": {"id": config["id"]}, "nodes": [1.0] * 100}, {}, api_key
        finally:
            with state["lock"]:
                state["active"] -= 1

    monkeypatch.setattr(module, "_send_and_wait", send)
    monkeypatch.setattr(module, "server_info", lambda base_url, api_key: state["info"])
    return state


def test_cases_are_returned_in_completion_order(server):
    slow = threading.Event()
    names = []
    for case in vt.run_many("http://server", {"slow": {"id": 0, "wait": slow}, "fast": {"id": 1}, "last": {"id": 2}},
                            parallel=2):
        assert case.ok
        names.append(case.name)
        if case.name == "last":
            slow.set()
    assert names == ["fast", "last", "slow"]


def test_failures_do_not_stop_other_cases(server):
    def broken():
        raise KeyError("no such wall")

    results = {c.name: c for c in vt.run_many("http://server", {
        "solver": {"id": 0, "fail": True}, "input": broken, "good": lambda: {"id": 2}})}
    assert isinstance(results["solver"].error, vt.RunCalcAPIError)
    assert isinstance(results["input"].error, KeyError)
    assert not results["input"].ok and results["input"].result is None
    assert results["good"].result.artifact_dir == "run-2"
    # Only the part needed to restore time stamps is kept.
    assert results["good"].result.config == {"simulation": {"id": 2}}


@pytest.mark.parametrize("info, parallel, expected", [
    ({"max_workers": 3}, None, 4), ({}, None, 2), ({"max_workers": 3}, 1, 1)])
def test_inputs_are_built_only_when_needed(server, info, parallel, expected):
    server["info"] = info
    built = []
    gate = threading.Event()

    def cases():
        for i in range(12):
            yield i, lambda i=i: built.append(i) or {"id": i, "wait": gate}

    run = vt.run_many("http://server", cases(), parallel=parallel)
    assert built == []
    threading.Timer(0.2, gate.set).start()
    next(run)
    assert len(built) <= 2 * expected
    assert sum(1 for _ in run) == 11
    assert server["peak"] == expected


def test_mistakes_in_cases_are_raised_after_finished_results(server):
    run = vt.run_many("http://server", [("a", {"id": 0}), ("a", {"id": 1})])
    assert next(run).name == "a"
    with pytest.raises(ValueError, match="重複"):
        next(run)
    with pytest.raises(TypeError, match="enumerate"):
        list(vt.run_many("http://server", [{"id": 0}]))
    with pytest.raises(ValueError, match="parallel"):
        vt.run_many("http://server", {}, parallel=0)
    assert list(vt.run_many("http://server", {})) == []


def test_warnings_name_the_case(server):
    with pytest.warns(UserWarning, match="north: unknown key"):
        list(vt.run_many("http://server", {"north": {"id": 0, "warnings": ["unknown key"]}}))


@pytest.mark.parametrize("status_code, deleted", [(202, ["run-1"]), (200, [])])
def test_leaving_the_loop_cancels_only_own_runs(status_code, deleted):
    """HTTP 200 means the server already had the same input running for someone else."""
    calls = {"posts": 0, "deleted": []}
    second_posted = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            index = calls["posts"]
            calls["posts"] += 1
            self.reply(status_code, {"run_id": f"run-{index}", "status": "queued"})
            if index == 1:
                second_posted.set()

        def do_GET(self):
            if self.path == "/runs/run-0":
                self.reply(200, {"status": "succeeded"})
            elif self.path == "/runs/run-0/result":
                self.reply(200, {"result": {"status": "ok", "artifact_dir": "a", "result_files": {"schema": "s"}}})
            elif self.path == "/version":
                self.reply(200, {"max_workers": 1})
            else:
                self.reply(200, {"status": "running"})

        def do_DELETE(self):
            calls["deleted"].append(self.path.rsplit("/", 1)[1])
            self.reply(200, {"status": "cancelled"})

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        cases = {"done": {"nodes": []}, "waiting": {"nodes": [{"key": "a"}]}}
        run = vt.run_many(f"http://127.0.0.1:{http.server_address[1]}", cases, parallel=1)
        first = next(run)
        assert first.name == "done" and first.ok
        assert second_posted.wait(5)
        run.close()
    finally:
        http.shutdown()
    assert calls["posts"] == 2
    assert calls["deleted"] == deleted


def test_nothing_is_sent_after_stopping(monkeypatch):
    from vtsimnx.run_calc import _http

    monkeypatch.setattr(_http, "_post_json", lambda *args, **kwargs: pytest.fail("sent"))
    stop = threading.Event()
    stop.set()
    with pytest.raises(_http.RunStopped):
        _http._submit_and_wait("http://server", payload={}, compress_request=False, timeout=1.0, stop=stop)
