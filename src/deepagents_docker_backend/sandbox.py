"""DockerSandbox: deepagents BackendProtocol implementation on DockerRuntime.

Absorbs the best of both worlds:

* from the official protocol school (deepagents-docker-backend-sandbox): implement
  ``execute()`` and inherit every file operation from ``BaseSandbox`` (ls/read/
  write/edit/glob/grep/upload/download) instead of hand-rolling them; clean
  ``timeout=0`` -> no-timeout semantics; exit 124 timeout convention.
* from production practice (compile platform): in-container ``timeout -k``
  wrapping so processes die inside the sandbox (not just the socket wait),
  OOM/truncation flags surfaced, exec ledger + graceful kill, remote docker
  hosts, secure-by-default container posture (cap_drop ALL + no-new-privileges,
  no privileged unless explicitly requested).
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from deepagents.backends.protocol import ExecuteResponse
from deepagents.backends.sandbox import BaseSandbox

from .runtime import DockerRuntime, DockerRuntimeError, RuntimeConfig

if TYPE_CHECKING:
    from typing_extensions import Self  # noqa: F401  (3.10-safe)

__all__ = ["DockerSandbox", "RuntimeConfig"]


class DockerSandbox(BaseSandbox):
    """Deep Agents backend that executes in a Docker container.

    Usage::

        with DockerSandbox.create(image="python:3.11-slim") as sb:
            agent = create_deep_agent(backend=sb, ...)
    """

    def __init__(self, runtime: DockerRuntime, *, default_timeout: int | None = None,
                 keep_alive: bool = False) -> None:
        self._runtime = runtime
        self._default_timeout = (
            default_timeout if default_timeout is not None else runtime.config.default_timeout
        )
        self._keep_alive = keep_alive
        self._started = False

    # -- construction ---------------------------------------------------------

    @classmethod
    def create(cls, *, config: RuntimeConfig | None = None,
               docker_host: str | None = None,
               autostart: bool = True, **overrides):
        """Build a sandbox. Keyword shortcuts override ``RuntimeConfig`` fields."""
        cfg = config or RuntimeConfig()
        if overrides:
            known = {k: v for k, v in overrides.items() if k in cfg.__dataclass_fields__}
            unknown = set(overrides) - set(known)
            if unknown:
                raise TypeError(f"unknown RuntimeConfig fields: {sorted(unknown)}")
            cfg = RuntimeConfig(**{**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
                                   **known})
        sandbox = cls(DockerRuntime(cfg, docker_host=docker_host))
        if autostart:
            sandbox.start()
        return sandbox

    def start(self) -> str:
        cid = self._runtime.start()
        self._started = True
        return cid

    # -- protocol surface -------------------------------------------------------

    @property
    def id(self) -> str:
        return self._runtime.container_id or "unstarted"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a shell command; timeout None->default, 0->unbounded."""
        effective = self._default_timeout if timeout is None else timeout
        result = self._runtime.run(command, timeout=effective)
        output = result.output
        if result.timed_out:
            output = (output + "\n" if output else "") + "<timeout: command killed>"
        elif result.oom_killed:
            output = (output + "\n" if output else "") + "<killed: out of memory>"
        return ExecuteResponse(
            output=output,
            exit_code=result.exit_code,
            truncated=result.truncated,
        )

    # -- file transport: tar-piped fast paths (override BaseSandbox's
    #    execute()-delegating defaults; partial-success contract kept) --------

    def upload_files(self, files):
        from deepagents.backends.protocol import FileUploadResponse  # noqa: PLC0415
        import posixpath  # noqa: PLC0415

        responses = []
        # group by parent dir so one put_archive per directory suffices
        by_dir: dict[str, dict[str, bytes]] = {}
        for path, content in files:
            if not path.startswith("/"):
                responses.append(FileUploadResponse(path=path,
                                                   error="invalid_path"))
                continue
            by_dir.setdefault(posixpath.dirname(path), {})[path] = content
        for directory, group in by_dir.items():
            try:
                # ensure dir exists, then drop files in (shlex-quoted: repr()
                # would let $/backticks inside paths expand inside the shell)
                self._runtime.run(f"mkdir -p {shlex.quote(directory)}")
                self._runtime.put_archive(directory, {
                    name: data for name, data in group.items()})
                for name in group:
                    responses.append(FileUploadResponse(path=name, error=None))
            except DockerRuntimeError as exc:
                for name in group:
                    responses.append(FileUploadResponse(path=name,
                                                        error=str(exc)[:200]))
        return responses

    def download_files(self, paths):
        from deepagents.backends.protocol import FileDownloadResponse  # noqa: PLC0415

        responses = []
        for path in paths:
            try:
                data = self._runtime.get_archive(path)
                responses.append(FileDownloadResponse(path=path, content=data,
                                                      error=None))
            except DockerRuntimeError:
                responses.append(FileDownloadResponse(path=path, content=None,
                                                      error="file_not_found"))
        return responses

    # -- extras beyond the protocol (opt-in conveniences) -----------------------

    @property
    def container_id(self) -> str | None:
        return self._runtime.container_id

    @property
    def info(self) -> dict:
        cfg = self._runtime.config
        return {
            "image": cfg.image,
            "container_id": self._runtime.container_id,
            "privileged": cfg.privileged,
            "docker_host": self._runtime.docker_host,
            "default_timeout": self._default_timeout,
        }

    def with_mount(self, host_path: str, container_path: str, mode: str = "rw") -> None:
        """Register a bind mount (must be called before start())."""
        self._runtime.config.volumes[host_path] = {"bind": container_path, "mode": mode}

    # -- lifecycle ---------------------------------------------------------------

    def __enter__(self) -> "DockerSandbox":
        if not self._started:
            self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop and (unless keep_alive) remove the container. Idempotent."""
        self._runtime.close(remove=not self._keep_alive)


# Naming alias: native packages use the *Backend suffix
# (FilesystemBackend, StateBackend); the executable flavor of that role is
# DockerSandbox. Import either name — identical class.
DockerBackend = DockerSandbox
