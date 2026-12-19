"""Docker runtime layer: client management, container lifecycle, exec channel.

All hard-won production semantics live here:

* exec-stream channel (docker-py ``exec_start(socket=True)``) — no in-container
  HTTP helper, no extra daemon, no port exposure.
* Dual-layer timeout: the command body is wrapped with in-container
  ``timeout -k GRACE N`` so processes actually die *inside* the container even
  when the caller gives up on the socket; the outer socket read deadline is the
  second belt. (Lesson: a socket timeout alone only ends the *wait* — the
  container process keeps running and holds the exec stream open.)
* Process-group kill on teardown (SIGTERM sweep of active execs before remove).
* OOM detection via container/exec inspect (exit code 137 alone is ambiguous).
* Remote docker hosts (``tcp://``/``ssh://`` DOCKER_HOST) with client caching.
* Image self-heal: pull on missing image with typed error.
"""

from __future__ import annotations

import io
import os
import shlex
import tarfile
import threading
import warnings
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_EXEC_TIMEOUT = 3600
_KILL_GRACE_SECONDS = 60


class DockerRuntimeError(RuntimeError):
    """Base error for runtime-layer failures."""


class ImageNotFoundError(DockerRuntimeError):
    """Raised when an image is absent locally and pull failed."""


class ContainerStartError(DockerRuntimeError):
    """Raised when a container could not be created/started."""


@dataclass
class ExecResult:
    """Raw exec outcome before protocol mapping."""

    exit_code: int | None
    output: str
    timed_out: bool = False
    oom_killed: bool = False
    truncated: bool = False


@dataclass
class RuntimeConfig:
    """Container posture. Secure-by-default; compile workloads opt in."""

    image: str = "python:3.11-slim"
    name_prefix: str = "da-sbx"
    workdir: str = "/workspace"
    # resource limits (cgroup-agnostic; honored by docker on v1 and v2)
    mem_limit: str | None = None          # e.g. "4g"
    nano_cpus: int | None = None          # 1 cpu == 1_000_000_000
    pids_limit: int | None = 4096
    shm_size: str | None = None           # e.g. "256m" — big C++ links need it
    # security posture
    privileged: bool = False
    cap_drop: tuple[str, ...] = ("ALL",)
    security_opt: tuple[str, ...] = ("no-new-privileges:true",)
    read_only_rootfs: bool = False        # with tmpfs over /tmp
    user: str | None = None               # e.g. "1000:1000"; None = image default
    network: str | None = None            # None = bridge; "none" to isolate
    # mounts
    volumes: dict[str, dict[str, str]] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    # exec behaviour
    default_timeout: int = _DEFAULT_EXEC_TIMEOUT
    kill_grace: int = _KILL_GRACE_SECONDS
    max_output_bytes: int = 1 << 20       # 1 MiB inline cap -> truncated=True
    auto_remove: bool = True


class DockerRuntime:
    """Owns one sandbox container and its exec channel."""

    def __init__(self, config: RuntimeConfig, *, docker_host: str | None = None) -> None:
        self.config = config
        self.docker_host = docker_host or os.environ.get("DOCKER_HOST") or None
        self._client: Any | None = None
        self._container: Any | None = None
        self._exec_lock = threading.Lock()
        self._active_execs: set[str] = set()  # docker exec ids currently streaming
        self._closed = False

    # -- client / image -----------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import docker  # noqa: PLC0415
            except ImportError as exc:  # pragma: no cover
                raise DockerRuntimeError(
                    "docker SDK not installed; pip install deepagents-docker-backend[docker]"
                ) from exc
            if self.docker_host:
                self._client = docker.DockerClient(base_url=self.docker_host)
            else:
                self._client = docker.from_env()
        return self._client

    def _ensure_image(self, image: str) -> None:
        try:
            self.client.images.get(image)
        except Exception as exc:  # docker.errors.ImageNotFound or APIError
            if not _looks_like_missing_image(exc):
                raise
            try:
                self.client.images.pull(image)
            except Exception as pull_exc:  # pragma: no cover
                raise ImageNotFoundError(
                    f"image {image!r} not found locally and pull failed: {pull_exc}"
                ) from pull_exc

    # -- container lifecycle --------------------------------------------------

    def start(self) -> str:
        """Create+start the sandbox container. Returns container id."""
        if self._container is not None:
            return self._container.id
        cfg = self.config
        self._ensure_image(cfg.image)
        host_config: dict[str, Any] = {
            "binds": [f"{src}:{dst.get('bind', src)}:{dst.get('mode', 'rw')}"
                      for src, dst in cfg.volumes.items()
                      if isinstance(dst, dict)] or None,
            "cap_drop": list(cfg.cap_drop) if not cfg.privileged else None,
            "privileged": cfg.privileged,
            "security_opt": list(cfg.security_opt) if not cfg.privileged else None,
            "read_only": cfg.read_only_rootfs or None,
            "tmpfs": {"/tmp": ""} if cfg.read_only_rootfs else None,
            "pids_limit": cfg.pids_limit,
            "network_mode": cfg.network,
        }
        if cfg.mem_limit:
            host_config["mem_limit"] = cfg.mem_limit
        if cfg.nano_cpus:
            host_config["nano_cpus"] = cfg.nano_cpus
        if cfg.shm_size:
            host_config["shm_size"] = cfg.shm_size
        host_config = {k: v for k, v in host_config.items() if v is not None}
        try:
            # docker-py Containers.create spreads host-level kwargs into
            # HostConfig itself; there is no `host_config=` parameter.
            self._container = self.client.containers.create(
                image=cfg.image,
                command="sleep infinity",
                name=_default_name(cfg.name_prefix),
                working_dir=cfg.workdir,
                environment=cfg.environment or None,
                user=cfg.user,
                labels={"deepagents-docker-backend": "1"},
                auto_remove=False,  # we manage removal (need inspect for OOM first)
                **host_config,
            )
            self._container.start()
        except DockerRuntimeError:
            raise
        except Exception as exc:
            raise ContainerStartError(f"failed to start sandbox container: {exc}") from exc
        return self._container.id

    @property
    def container_id(self) -> str | None:
        return self._container.id if self._container else None

    # -- exec channel ---------------------------------------------------------

    def run(self, command: str, *, timeout: int | None = None,
            cwd: str | None = None) -> ExecResult:
        """Execute ``command`` inside the container via the exec stream.

        Semantics:
        * ``timeout`` None  -> config.default_timeout
        * ``timeout`` 0/negative -> no in-container wrapper, no socket deadline
        * on timeout the in-container ``timeout -k`` kills the tree and the
          socket read also has a hard deadline (belt and braces)
        """
        if self._container is None:
            raise DockerRuntimeError("runtime not started; call start() first")
        if self._closed:
            raise DockerRuntimeError("runtime is closed")
        cfg = self.config
        effective = cfg.default_timeout if timeout is None else timeout
        wrap = effective > 0

        body = command if not cwd else f"cd {shlex.quote(cwd)} 2>/dev/null || true; {command}"
        full = (
            f"timeout -k {cfg.kill_grace} {effective} bash -c {shlex.quote(body)}"
            if wrap else f"bash -c {shlex.quote(body)}"
        )

        socket_deadline = effective + cfg.kill_grace + 30 if wrap else None
        exec_id = self.client.api.exec_create(
            self._container.id, ["/bin/sh", "-c", full], workdir=cfg.workdir,
        )["Id"]
        with self._exec_lock:
            self._active_execs.add(exec_id)
        try:
            stream = self.client.api.exec_start(exec_id, socket=True, tty=False,
                                                demux=False)
            raw = self._drain(stream, socket_deadline)
        finally:
            with self._exec_lock:
                self._active_execs.discard(exec_id)

        exit_code = self._inspect_exit_code(exec_id)
        text, truncated = _decode_bounded(raw, cfg.max_output_bytes)

        # timeout(1) semantics: 124 on TERM-after-timeout, 137 when -k escalated
        # to SIGKILL. 137 is also the OOM code, so disambiguate via inspect.
        oom = exit_code == 137 and self._inspect_oom(exec_id)
        timed_out = exit_code == 124 or (exit_code == 137 and not oom and wrap)
        return ExecResult(exit_code=exit_code, output=text,
                          timed_out=timed_out, oom_killed=oom, truncated=truncated)

    def _drain(self, stream: Any, deadline: float | None) -> bytes:
        """Read the exec socket to EOF with a wall-clock deadline.

        Docker's non-TTY exec attach stream uses the multiplexed frame protocol
        (8-byte header: [stream_type][0 0 0][big-endian payload length]).
        Frames are parsed here so no header bytes leak into the output;
        stdout and stderr are returned concatenated (the protocol surface
        merges them anyway).
        """
        import struct  # noqa: PLC0415
        import time  # noqa: PLC0415

        sock = getattr(stream, "_sock", stream)
        max_read = self.config.max_output_bytes + (64 << 10)

        def _recv_exactly(n: int, until: float | None) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                if until is not None:
                    remain = until - time.monotonic()
                    if remain <= 0:
                        self.kill_active_execs()
                        raise TimeoutError("socket deadline")
                    try:
                        sock.settimeout(min(remain, 30.0))
                    except (AttributeError, OSError):
                        pass
                try:
                    chunk = sock.recv(n - len(buf))
                except OSError:
                    raise TimeoutError("socket closed" if not buf else "read error") from None
                if not chunk:
                    if not buf:
                        raise EOFError
                    raise TimeoutError("partial frame")
                buf.extend(chunk)
            return bytes(buf)

        out: list[bytes] = []
        total = 0
        until = (time.monotonic() + deadline) if deadline is not None else None
        try:
            while True:
                try:
                    header = _recv_exactly(8, until)
                except EOFError:
                    break
                stream_type = header[0]
                (length,) = struct.unpack(">I", header[4:8])
                if stream_type not in (0, 1, 2) or length > (1 << 26):
                    # unframed fallback (some engines/proxies pass raw streams):
                    # reinterpret header bytes as payload and read to EOF.
                    out.append(header)
                    total += len(header)
                    try:
                        while True:
                            try:
                                chunk = sock.recv(65536)
                            except OSError:
                                break
                            if not chunk:
                                break
                            out.append(chunk)
                            total += len(chunk)
                            if total > max_read:
                                break
                    finally:
                        pass
                    break
                if length:
                    payload = _recv_exactly(length, until)
                    if stream_type in (1, 2) or stream_type == 0:
                        out.append(payload)
                    total += length
                if total > max_read:  # runaway output guard
                    break
        except TimeoutError:
            pass
        finally:
            try:
                stream.close()
            except Exception:  # pragma: no cover
                pass
        return b"".join(out)

    def kill_active_execs(self, sig: int = 15) -> int:
        """Signal every currently-streaming exec (best-effort)."""
        killed = 0
        with self._exec_lock:
            ids = list(self._active_execs)
        for eid in ids:
            try:
                info = self.client.api.exec_inspect(eid)
                pid = info.get("Pid")
                if pid:
                    self._container.exec_run(
                        ["kill", f"-{sig}", str(pid)], stdout=False, stderr=False)
                    killed += 1
            except Exception:  # pragma: no cover
                continue
        return killed

    def _inspect_exit_code(self, exec_id: str) -> int | None:
        try:
            return self.client.api.exec_inspect(exec_id).get("ExitCode")
        except Exception:  # pragma: no cover
            return None

    def _inspect_oom(self, exec_id: str) -> bool:
        try:
            info = self.client.api.exec_inspect(exec_id)
            if info.get("ExitCode") != 137:
                return False
            attrs = self.client.api.inspect_container(self._container.id)
            state = attrs.get("State", {})
            # OOMKilled flag lives on the container/exec state depending on engine
            return bool(state.get("OOMKilled")) or "memory" in (
                state.get("Error", "") or "").lower()
        except Exception:  # pragma: no cover
            return False

    # -- file transport (tar pipes, no helper) ---------------------------------

    def put_archive(self, dest_dir: str, files: dict[str, bytes]) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, content in files.items():
                info = tarfile.TarInfo(name=os.path.basename(name.rstrip("/")))
                info.size = len(content)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(content))
        ok = self.client.api.put_archive(self._container.id, dest_dir, buf.getvalue())
        if not ok:
            raise DockerRuntimeError(f"put_archive to {dest_dir!r} rejected")

    def get_archive(self, path: str) -> bytes:
        try:
            out, _ = self.client.api.get_archive(self._container.id, path)
        except DockerRuntimeError:
            raise
        except Exception as exc:  # docker.errors.NotFound et al.
            raise DockerRuntimeError(f"download failed for {path!r}: {exc}") from exc
        buf = io.BytesIO(b"".join(out))
        with tarfile.open(fileobj=buf) as tar:
            for member in tar.getmembers():
                if member.isfile():
                    f = tar.extractfile(member)
                    return f.read() if f else b""
        raise DockerRuntimeError(f"no regular file inside archive {path!r}")

    # -- teardown -------------------------------------------------------------

    def close(self, *, remove: bool = True, force: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        self.kill_active_execs(sig=9)
        if self._container is None:
            return
        try:
            if remove:
                self._container.remove(force=force, v=True)
            else:
                self._container.stop(timeout=self.config.kill_grace)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"container teardown failed: {exc}", stacklevel=2)

    # -- context manager --------------------------------------------------------

    def __enter__(self) -> DockerRuntime:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _decode_bounded(raw: bytes, limit: int) -> tuple[str, bool]:
    truncated = len(raw) > limit
    data = raw[:limit]
    return data.decode("utf-8", errors="replace"), truncated


def _looks_like_missing_image(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "imagenotfound" in name or "not found" in msg and "image" in msg


def _default_name(prefix: str) -> str | None:
    if not prefix:
        return None
    import uuid  # noqa: PLC0415
    return f"{prefix}-{uuid.uuid4().hex[:8]}"
