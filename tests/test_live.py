"""Live tests against a real docker daemon (skipped when unavailable).

Run: python -m pytest tests/ -v
"""

from __future__ import annotations

import io
import os
import tarfile

import pytest

docker = pytest.importorskip("docker")

try:
    _client = docker.from_env()
    _client.ping()
    _DAEMON = True
except Exception:
    _DAEMON = False

pytestmark = pytest.mark.skipif(not _DAEMON, reason="no docker daemon")


def _pick_image() -> str:
    """Prefer explicit env override, else first locally-present suitable image."""
    env = os.environ.get("DDS_TEST_IMAGE")
    if env:
        return env
    for cand in ("loongnix-build:23.2", "alpine:latest", "python:3.11-slim", "busybox:latest"):
        try:
            _client.images.get(cand)
            return cand
        except Exception:
            continue
    return "alpine:latest"  # last resort; pull failure -> skip in fixture


IMAGE = _pick_image()


@pytest.fixture(scope="module")
def sandbox():
    from deepagents_docker_backend import DockerSandbox, RuntimeConfig
    try:
        sb = DockerSandbox.create(config=RuntimeConfig(image=IMAGE,
                                                       network="none"))
    except Exception as exc:
        pytest.skip(f"cannot start sandbox: {exc}")
    yield sb
    sb.close()


@pytest.fixture(scope="module")
def has_python3(sandbox):
    """BaseSandbox's read/ls/grep/edit build in-container python3 scripts.

    Images without python3 (bare alpine) legitimately cannot serve those
    operations; tests that exercise them skip instead of fail.
    """
    res = sandbox.execute("command -v python3 >/dev/null 2>&1; echo rc=$?")
    return "rc=0" in res.output


def test_protocol_compliance(sandbox):
    from deepagents.backends.protocol import SandboxBackendProtocol
    assert isinstance(sandbox, SandboxBackendProtocol)


def test_execute_roundtrip(sandbox):
    resp = sandbox.execute("echo hello-docker")
    assert resp.exit_code == 0
    assert "hello-docker" in resp.output


def test_execute_stderr_merged(sandbox):
    resp = sandbox.execute("echo to-stderr 1>&2")
    assert "to-stderr" in resp.output


def test_exit_code_propagates(sandbox):
    resp = sandbox.execute("exit 42")
    assert resp.exit_code == 42


def test_timeout_semantics(sandbox):
    resp = sandbox.execute("sleep 30", timeout=2)
    # GNU timeout -> 124; busybox timeout propagates signal status -> 143/137
    assert resp.exit_code in (124, 137, 143, -1)
    assert "<timeout: command killed>" in resp.output


def test_zero_timeout_means_unbounded(sandbox):
    resp = sandbox.execute("echo fast", timeout=0)
    assert resp.exit_code == 0


def test_truncation_flag(sandbox):
    from deepagents_docker_backend import DockerSandbox, RuntimeConfig
    sb = DockerSandbox.create(config=RuntimeConfig(image=IMAGE, network="none",
                                                   max_output_bytes=1024))
    try:
        resp = sb.execute("head -c 5000 /dev/zero | tr '\\0' 'x'")
        assert resp.truncated is True
    finally:
        sb.close()


def test_read_write_via_protocol(sandbox, has_python3):
    if not has_python3:
        pytest.skip("BaseSandbox read/edit require in-container python3")
    up = sandbox.upload_files([("/tmp/hello.txt", b"content-42")])
    assert up[0].error is None
    rd = sandbox.read("/tmp/hello.txt")
    assert "content-42" in (rd.file_data or {}).get("content", "")
    ed = sandbox.edit("/tmp/hello.txt", "content-42", "content-43")
    assert ed.error is None or getattr(ed, "error", None) is None
    rd2 = sandbox.read("/tmp/hello.txt")
    assert "content-43" in (rd2.file_data or {}).get("content", "")


def test_download_files(sandbox, has_python3):
    if not has_python3:
        pytest.skip("depends on edit() from test_read_write_via_protocol")
    dl = sandbox.download_files(["/tmp/hello.txt", "/tmp/definitely-missing"])
    assert dl[0].content == b"content-43"
    assert dl[1].error == "file_not_found"


def test_ls_and_grep(sandbox, has_python3):
    if not has_python3:
        pytest.skip("BaseSandbox ls/grep require in-container python3")
    ls = sandbox.ls("/tmp")
    names = [e.get("path") or e.get("name") for e in ls.entries or []]
    assert any("hello.txt" in (n or "") for n in names)
    gr = sandbox.grep("content-43", path="/tmp")
    assert gr.error is None


def test_id_and_info(sandbox):
    assert sandbox.id and sandbox.id != "unstarted"
    assert sandbox.info["image"] == IMAGE


def test_capabilities_probe(sandbox):
    caps = sandbox._runtime.capabilities
    assert set(caps) == {"bash", "timeout_k", "timeout"}
    assert all(isinstance(v, bool) for v in caps.values())


def test_shell_meta_path_literal(sandbox):
    """Paths with $() and quotes must land on disk verbatim, not expand."""
    tricky = "/tmp/evil $(touch /tmp/PWNED) `id` .txt"
    up = sandbox.upload_files([(tricky, b"safe")])
    assert up[0].error is None
    hit = sandbox.execute("ls /tmp/PWNED >/dev/null 2>&1; echo rc=$?")
    assert "rc=0" not in hit.output  # PWNED marker must NOT exist (GNU ls: 2, busybox ls: 1)
    dl = sandbox.download_files([tricky])
    assert dl[0].content == b"safe"


def test_close_is_idempotent():
    from deepagents_docker_backend import DockerSandbox, RuntimeConfig
    sb = DockerSandbox.create(config=RuntimeConfig(image=IMAGE))
    cid = sb.id
    sb.close()
    sb.close()  # no raise
    with pytest.raises(Exception):
        _client.containers.get(cid)
