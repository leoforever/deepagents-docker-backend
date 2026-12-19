"""Unit tests for command composition & config plumbing (no daemon needed)."""

from __future__ import annotations

from deepagents_docker_backend.runtime import DockerRuntime, RuntimeConfig


def _rt(probe, grace=60):
    rt = DockerRuntime(RuntimeConfig(kill_grace=grace))
    rt._probe = probe
    return rt


def test_compose_bash_gnu_timeout():
    rt = _rt({"bash": True, "timeout_k": True, "timeout": True})
    cmd = rt._compose("echo hi", 30)
    assert cmd == "timeout -k 60 30 bash -c 'echo hi'"


def test_compose_no_bash_falls_back_to_sh():
    rt = _rt({"bash": False, "timeout_k": True, "timeout": True})
    cmd = rt._compose("echo hi", 30)
    assert " /bin/sh -c " in cmd and "bash" not in cmd


def test_compose_busybox_timeout_no_k():
    rt = _rt({"bash": True, "timeout_k": False, "timeout": True})
    cmd = rt._compose("sleep 5", 10)
    assert cmd.startswith("timeout 10 bash -c") and "-k" not in cmd


def test_compose_no_timeout_at_all():
    rt = _rt({"bash": True, "timeout_k": False, "timeout": False})
    cmd = rt._compose("ls", 10)
    assert cmd == "bash -c ls"


def test_compose_unbounded_ignores_wrappers():
    rt = _rt({"bash": True, "timeout_k": True, "timeout": True})
    assert rt._compose("ls", 0) == "bash -c ls"


def test_compose_quotes_injection_safely():
    rt = _rt({"bash": True, "timeout_k": True, "timeout": True})
    body = "echo '$(pwned)`x`'"
    cmd = rt._compose(body, 5)
    import shlex as _shlex
    assert _shlex.quote(body) in cmd  # payload survived as one quoted token


def test_looks_like_missing_image():
    from deepagents_docker_backend.runtime import _looks_like_missing_image

    class ImageNotFound(Exception):
        pass

    assert _looks_like_missing_image(ImageNotFound("nothing to see"))
    assert _looks_like_missing_image(Exception("image foo: not found"))
    assert not _looks_like_missing_image(Exception("permission denied"))


def test_probe_caps_dict_property():
    rt = DockerRuntime(RuntimeConfig())
    assert rt.capabilities == {}  # before start


def test_close_respects_auto_remove_flag(monkeypatch):
    # auto_remove wired through close(): remove=None must read config
    rt = DockerRuntime(RuntimeConfig(auto_remove=False))
    calls = {}

    class FakeContainer:
        id = "x"
        def remove(self, **kw): calls["remove"] = kw
        def stop(self, **kw): calls["stop"] = kw

    rt._container = FakeContainer()
    rt._closed = False
    rt.kill_active_execs = lambda sig=15: 0  # type: ignore[method-assign]
    rt.close()
    assert "stop" in calls and "remove" not in calls
