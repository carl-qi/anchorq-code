"""Request filtering of the teleop control panel in ``scripts/frs_libero_mwe.py``.

The panel has no authentication and is meant to be reached on loopback (or through
an SSH port forward). These tests check the two browser-facing guards:

* requests whose ``Host`` header names another domain get 403 (DNS rebinding), and
* ``POST /cmd`` without a JSON content type gets 415 (cross-origin "simple" posts).

The script imports LIBERO and pi0 at module level, so those imports are stubbed out;
only the HTTP backend is exercised.
"""

import http.client
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "frs_libero_mwe.py"

_STUBS = {
    "libero": {},
    "libero.libero": {"benchmark": None, "get_libero_path": None},
    "libero.libero.envs": {"OffScreenRenderEnv": None},
    "openpi_client": {"image_tools": None},
    "anchorq.utils.pi0_integration": {"Pi0Wrapper": None},
}


@pytest.fixture(scope="module")
def mwe(monkeypatch_module):
    for name, attrs in _STUBS.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch_module.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("_frs_libero_mwe_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def monkeypatch_module():
    patcher = pytest.MonkeyPatch()
    yield patcher
    patcher.undo()


@pytest.fixture()
def panel(mwe):
    backend = mwe.WebBackend("127.0.0.1", 0, default_key=None)
    backend.start()
    port = backend._server.server_address[1]
    yield backend, port
    backend.stop()


def _request(port, method, path, host, body=None, content_type=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest(method, path, skip_host=True)
    if host is not None:
        conn.putheader("Host", host)
    if content_type is not None:
        conn.putheader("Content-Type", content_type)
    data = body.encode() if body is not None else b""
    conn.putheader("Content-Length", str(len(data)))
    conn.endheaders(data)
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response.status, payload


@pytest.mark.parametrize(
    "header, allowed",
    [
        ("127.0.0.1:8765", True),
        ("localhost:8765", True),
        ("LOCALHOST", True),
        ("[::1]:8765", True),
        ("10.1.2.3:8765", True),
        ("bind-host.internal:8765", True),
        ("evil.example.com:8765", False),
        ("localhost.evil.example.com", False),
        ("", False),
        (None, False),
    ],
)
def test_host_header_allowed(mwe, header, allowed):
    assert mwe._host_header_allowed(header, "bind-host.internal") is allowed


def test_get_page_with_loopback_host(panel):
    _, port = panel
    status, body = _request(port, "GET", "/", f"localhost:{port}")
    assert status == 200
    assert b"<html" in body.lower()


def test_rebinding_host_is_rejected(panel):
    _, port = panel
    assert _request(port, "GET", "/", f"evil.example.com:{port}")[0] == 403
    payload = json.dumps({"keys": "w"})
    status, _ = _request(port, "POST", "/cmd", f"evil.example.com:{port}", payload, "application/json")
    assert status == 403


def test_post_requires_json(panel):
    backend, port = panel
    host = f"127.0.0.1:{port}"
    assert _request(port, "POST", "/cmd", host, "keys=w", "text/plain")[0] == 415
    assert _request(port, "POST", "/cmd", host, "keys=w", "application/x-www-form-urlencoded")[0] == 415
    assert backend._cmd_q.empty()

    status, body = _request(port, "POST", "/cmd", host, json.dumps({"keys": "wd"}), "application/json")
    assert status == 200
    assert json.loads(body)["message"] == "queued 'wd'"
    assert backend._cmd_q.get_nowait() == "wd"


def test_post_non_object_json_is_queued_as_text(panel):
    backend, port = panel
    status, _ = _request(port, "POST", "/cmd", f"127.0.0.1:{port}", json.dumps("q"), "application/json")
    assert status == 200
    assert backend._cmd_q.get_nowait() == "q"


def test_post_oversized_body_is_rejected(panel):
    backend, port = panel
    status, _ = _request(port, "POST", "/cmd", f"127.0.0.1:{port}", "x" * 5000, "application/json")
    assert status == 400
    assert backend._cmd_q.empty()
