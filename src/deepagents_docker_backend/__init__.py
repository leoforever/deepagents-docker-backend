"""deepagents-docker-backend: production-grade Docker backend for Deep Agents."""

from .runtime import (
    ContainerStartError,
    DockerRuntime,
    DockerRuntimeError,
    ExecResult,
    ImageNotFoundError,
    RuntimeConfig,
)
from .sandbox import DockerBackend, DockerSandbox

__version__ = "0.1.0"
__all__ = [
    "DockerSandbox",
    "DockerBackend",  # alias, mirrors the *Backend naming of native backends
    "DockerRuntime",
    "RuntimeConfig",
    "ExecResult",
    "DockerRuntimeError",
    "ImageNotFoundError",
    "ContainerStartError",
    "__version__",
]
