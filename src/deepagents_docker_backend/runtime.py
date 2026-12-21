"""Docker runtime layer: client management, container lifecycle, exec channel.

All hard-won production semantics live here:

* exec-stream channel (docker-py ``exec_start(socket=True)``) — no in-container
  HTTP helper, no extra daemon, no port exposure.
* Capability probe at start: bash / GNU ``timeout -k`` presence is detected
  inside the image once, and the exec wrapper degrades gracefully
  (bash→/bin/sh, timeout-k→timeout→none) so alpine/busybox/distroless-ish
  images work too.
* Dual-layer timeout: when GNU ``timeout -k`` is available, the command body is
  wrapped so processes actually die *inside* the container even when the caller
  gives up on the socket; the socket wall-clock deadline is always the second
  belt. (Lesson: a socket timeout alone only ends the *wait* — the container
  process keeps running and holds the exec stream open.)
* Timeout/OOM disambiguation by drain completion, not exit code guessing:
  socket-deadline exit => timed_out; natural EOF + 124 => timed_out;
  natural EOF + 137 => OOM-kill (heuristic; container exec OOM is not reliably
  reported via inspect on all engines).
* Exec ledger + shell-builtin kill sweep on teardown (works on busybox where
  /bin/kill does not exist as an external program).
* Remote docker hosts (``tcp://``/``ssh://`` DOCKER_HOST) with client caching.
* Image self-heal: pull on missing image with typed error.
"""

from __future__ import annotations

import io
import os
import shlex
import struct
import tarfile
import threading
import time
import uuid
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
    """Raised when a container could not be created/declared/started."""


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
    auto_remove: bool = True              # remove container on close()


class DockerRuntime:
    """Owns one sandbox container and its exec channel."""

    def __init__(self, config: RuntimeConfig, *, docker_host: str | None = None) -> None:
        self.config = config
        self.docker_host = docker_host or os.environ.get("DOCKER_HOST") or None
        self._client: Any | None = None
        self._container: Any | None = None
        self._exec_lock = threading.Lock()
        self._active_execs: set[str] = set()
        self._closed = False
        self._probe: dict[str, bool] | None = None

    # -- client / image -------------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import docker  # noqa: PLC0415
            except ImportError as exc:  # pragma: no cover
                raise DockerRuntimeError(
                    "docker SDK not installed; pip install docker>=7"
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

    # -- container lifecycle ----------------------------------------------------

    def start(self) -> str:
        """Create+start the sandbox container, probe capabilities. Returns id."""
        if self._container is not None:
            return self._container.id
        cfg = self.config
        self._ensure_image(cfg.image)
        binds = [
            f"{src}:{dst.get('bind', src)}:{dst.get('mode', 'rw')}"
            for src, dst in cfg.volumes.items() if isinstance(dst, dict)
        ]
        create_kwargs: dict[str, Any] = {
            "image": cfg.image,
            "command": "sleep infinity",
            "name": _default_name(cfg.name_prefix),
            "working_dir": cfg.workdir,
            "environment": cfg.environment or None,
            "user": cfg.user,
            "labels": {"deepagents-docker-backend": "1"},
            "auto_remove": False,  # we manage removal (and need inspect first)
            "network_mode": cfg.network,
            "binds": binds or None,
            "privileged": cfg.privileged or None,
            "cap_drop": list(cfg.cap_drop) if not cfg.privileged else None,
            "security_opt": list(cfg.security_opt) if not cfg.privileged else None,
            "read_only": cfg.read_only_rootfs or None,
            "tmpfs": {"/tmp": ""} if cfg.read_only_rootfs else None,
            "pids_limit": cfg.pids_limit,
            "mem_limit": cfg.mem_limit,
            "nano_cpus": cfg.nano_cpus,
            "shm_size": cfg.shm_size,
        }
        create_kwargs = {k: v for k, v in create_kwargs.items() if v is not None}
        try:
            self._container = self.client.containers.create(**create_kwargs)
            self._container.start()
            # ensure workdir exists even on images whose default WORKDIR is odd
            self._run_raw(f"mkdir -p {shlex.quote(cfg.workdir)}")
            self._probe = self._probe_capabilities()
        except DockerRuntimeError:
            raise
        except Exception as exc:
            raise ContainerStartError(f"failed to start sandbox container: {exc}") from exc
        return self._container.id

    @property
    def container_id(self) -> str | None:
        return self._container.id if self._container else None

    @property
    def capabilities(self) -> dict[str, bool]:
        """bash / GNU timeout -k availability detected inside the image."""
        return dict(self._probe or {})

    def _probe_capabilities(self) -> dict[str, bool]:
        script = (
            'if command -v bash >/dev/null 2>&1; then echo B=1; else echo B=0; fi; '
            'if timeout -k 1 2 true >/dev/null 2>&1; then echo K=1; '
            'elif timeout 2 true >/dev/null 2>&1; then echo K=0 T=1; '
            'else echo K=0 T=0; fi'
        )
        res = self._run_raw(script, timeout=15)
        out = res.output or ""
        bash = "B=1" in out
        gnu_k = "K=1" in out
        any_timeout = gnu_k or "T=1" in out
        return {"bash": bash, "timeout_k": gnu_k, "timeout": any_timeout}

    # -- exec channel -----------------------------------------------------------

    def _compose(self, body: str, effective: int) -> str:
        """Build the in-container command honoring the capability probe."""
        probe = self._probe or {"bash": True, "timeout_k": True, "timeout": True}
        shell = "bash" if probe.get("bash") else "/bin/sh"
        quoted = shlex.quote(body)
        if effective > 0 and probe.get("timeout_k"):
            # TERM at N, KILL at N+grace, inside the container
            return f"timeout -k {self.config.kill_grace} {effective} {shell} -c {quoted}"
        if effective > 0 and probe.get("timeout"):
            return f"timeout {effective} {shell} -c {quoted}"
        return f"{shell} -c {quoted}"

    def run(self, command: str, *, timeout: int | None = None,
            cwd: str | None = None) -> ExecResult:
        """Execute ``command`` inside the container via the exec stream.

        Timeout semantics:
        * ``timeout`` None -> config.default_timeout; 0/negative -> unbounded
        * with GNU timeout available: process gets TERM at N, KILL at N+grace
          *inside the container*
        * always: socket wall-clock deadline at N+grace+30 as second belt;
          hitting it marks ``timed_out`` regardless of exit code
        """
        if self._container is None:
            raise DockerRuntimeError("runtime not started; call start() first")
        if self._closed:
            raise DockerRuntimeError("runtime is closed")
        cfg = self.config
        effective = cfg.default_timeout if timeout is None else timeout
        body = (
            command if not cwd
            else f"cd {shlex.quote(cwd)} 2>/dev/null || true; {command}"
        )
        full = self._compose(body, effective)
        socket_deadline = (effective + cfg.kill_grace + 30) if effective > 0 else None

        raw, deadline_hit, exit_code = self._stream(full, socket_deadline)
        text, truncated = _decode_bounded(raw, cfg.max_output_bytes)

        # Timeout attribution: GNU timeout(1) reports 124; busybox timeout
        # propagates the child's signal status (143 = TERM at deadline,
        # 137 = KILL after grace). With the wrapper active, an externally
        # unsolicited 143 inside a fresh exec is the timeout's TERM.
        wrapped = effective > 0 and (self._probe or {}).get("timeout", True)
        timed_out = deadline_hit or exit_code == 124 or (wrapped and exit_code == 143)
        oom = (exit_code == 137 and not deadline_hit and not timed_out)
        return ExecResult(exit_code=exit_code, output=text,
                          timed_out=timed_out, oom_killed=oom, truncated=truncated)

    def _run_raw(self, script: str, *, timeout: int | None = 30) -> ExecResult:
        """Exec without wrapper (used for probe/kill); no ledger kill semantics."""
        full = f"/bin/sh -c {shlex.quote(script)}"
        deadline = (timeout + 10) if timeout and timeout > 0 else None
        raw, deadline_hit, exit_code = self._stream(full, deadline)
        text, truncated = _decode_bounded(raw, self.config.max_output_bytes)
        return ExecResult(exit_code=exit_code, output=text,
                          timed_out=deadline_hit, truncated=truncated)

    def _stream(self, full_cmd: str, socket_deadline: float | None
                ) -> tuple[bytes, bool, int | None]:
        """Create+start an exec, drain its framed stream. Returns
        (raw_bytes, deadline_hit, exit_code)."""
        exec_id = self.client.api.exec_create(
            self._container.id, ["/bin/sh", "-c", full_cmd],
            workdir=self.config.workdir,
        )["Id"]
        with self._exec_lock:
            self._active_execs.add(exec_id)
        deadline_hit = False
        try:
            stream = self.client.api.exec_start(exec_id, socket=True, tty=False,
                                                demux=False)
            raw, deadline_hit = self._drain(stream, socket_deadline)
        finally:
            with self._exec_lock:
                self._active_execs.discard(exec_id)
        exit_code = self._inspect_exit_code(exec_id)
        return raw, deadline_hit, exit_code

    def _drain(self, stream: Any, deadline: float | None) -> tuple[bytes, bool]:
        """Read the exec socket to EOF with a wall-clock deadline.

        Docker's non-TTY exec attach stream uses the multiplexed frame protocol
        (8-byte header: [stream_type][0 0 0][big-endian payload length]); frames
        are parsed so no header bytes leak into agent-visible output. Returns
        (payload_bytes, deadline_hit).
        """
        sock = getattr(stream, "_sock", stream)
        max_read = self.config.max_output_bytes + (64 << 10)
        out: list[bytes] = []
        total = 0
        deadline_hit = False
        until = (time.monotonic() + deadline) if deadline is not None else None

        def _recv_exactly(n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                if until is not None:
                    remain = until - time.monotonic()
                    if remain <= 0:
                        raise TimeoutError
                    sock_timeout = min(remain, 30.0)
                else:
                    sock_timeout = 30.0
                try:
                    sock.settimeout(sock_timeout)
                except (AttributeError, OSError):
                    pass
                try:
                    chunk = sock.recv(n - len(buf))
                except OSError:
                    if buf:  # mid-frame: socket died
                        raise TimeoutError from None
                    raise EOFError from None
                if not chunk:
                    if buf:
                        raise TimeoutError from None
                    raise EOFError
                buf.extend(chunk)
            return bytes(buf)

        try:
            while True:
                try:
                    header = _recv_exactly(8)
                except EOFError:
                    break
                stream_type = header[0]
                (length,) = struct.unpack(">I", header[4:8])
                if stream_type not in (0, 1, 2) or length > (1 << 26):
                    # Unframed fallback (some engines/proxies pass raw streams):
                    # the header bytes ARE payload; read the rest to EOF.
                    out.append(header)
                    total += len(header)
                    while total <= max_read:
                        if until is not None and time.monotonic() >= until:
                            deadline_hit = True
                            break
                        try:
                            sock.settimeout(30.0)
                            chunk = sock.recv(65536)
                        except OSError:
                            # includes socket timeout; the wall-clock check at
                            # the loop head decides whether we are done waiting
                            continue
                        if not chunk:
                            break
                        out.append(chunk)
                        total += len(chunk)
                    break
                if length:
                    out.append(_recv_exactly(length))
                    total += length
                if total > max_read:  # runaway-output guard
                    break
        except TimeoutError:
            deadline_hit = True
        finally:
            if deadline_hit:
                self.kill_active_execs(sig=9)
            try:
                stream.close()
            except Exception:  # pragma: no cover
                pass
        return b"".join(out), deadline_hit

    def kill_active_execs(self, sig: int = 15) -> int:
        """Signal every currently-streaming exec (shell builtin kill; works on
        busybox). Best-effort."""
        killed = 0
        with self._exec_lock:
            ids = list(self._active_execs)
        for eid in ids:
            try:
                pid = self.client.api.exec_inspect(eid).get("Pid")
                if pid:
                    self._run_raw(f"kill -{sig} {int(pid)} 2>/dev/null || true",
                                  timeout=10)
                    killed += 1
            except Exception:  # pragma: no cover
                continue
        return killed

    def _inspect_exit_code(self, exec_id: str) -> int | None:
        try:
            return self.client.api.exec_inspect(exec_id).get("ExitCode")
        except Exception:  # pragma: no cover
            return None

    # -- file transport (tar pipes, no helper) ----------------------------------

    def put_archive(self, dest_dir: str, files: dict[str, bytes]) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, content in files.items():
                base = os.path.basename(name.rstrip("/"))
                if not base:
                    raise DockerRuntimeError(f"invalid upload path {name!r}")
                info = tarfile.TarInfo(name=base)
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

    # -- teardown ---------------------------------------------------------------

    def close(self, *, remove: bool | None = None, force: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        self.kill_active_execs(sig=9)
        if self._container is None:
            return
        do_remove = self.config.auto_remove if remove is None else remove
        try:
            if do_remove:
                self._container.remove(force=force, v=True)
            else:
                self._container.stop(timeout=self.config.kill_grace)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"container teardown failed: {exc}", stacklevel=2)

    # -- context manager ----------------------------------------------------------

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
    return "imagenotfound" in name or ("not found" in msg and "image" in msg)


def _default_name(prefix: str) -> str | None:
    if not prefix:
        return None
    return f"{prefix}-{uuid.uuid4().hex[:8]}"
