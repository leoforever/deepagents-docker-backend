# deepagents-docker-backend

Production-grade **Docker execution backend for [Deep Agents](https://github.com/langchain-ai/deepagents)** — plug a container in as the agent's `backend=` and every tool call (execute / read / write / edit / ls / glob / grep / upload / download) runs inside it.

Class naming follows the native packages: `DockerSandbox` is the primary name
(matching `LangSmithSandbox`, the executable-sandbox family); `DockerBackend`
is an identical alias for the `*Backend` intuition.

```python
from deepagents import create_deep_agent
from deepagents_docker_backend import DockerSandbox, RuntimeConfig

with DockerSandbox.create(config=RuntimeConfig(image="python:3.11-slim")) as sb:
    agent = create_deep_agent(model=llm, backend=sb)
    agent.invoke({"messages": [{"role": "user", "content": "summarize this repo"}]})
```

## Why this exists

Most agent Docker backends wrap `client.containers.run("sh -c ...")` per call.
This library encodes what actually breaks when agents run **long, stateful,
hostile-output workloads** (compiler toolchains, package builds, hours-long
jobs) — battle-tested in a LoongArch compile platform that runs hundreds of
agent-driven builds a month:

| Problem | Naive approach | deepagents-docker-backend |
|---|---|---|
| "Timed-out" command keeps burning CPU forever | socket read gives up, container process lives on | **dual-layer kill**: command body wrapped in in-container `timeout -k N` (the process truly dies) + socket wall-clock deadline as second belt |
| Timeout vs OOM vs crash all blur into exit codes | `-1` or `137` everywhere | distinct semantics: `timed_out` (124/137+wrap), `oom_killed` (137 + exec inspect), `truncated` (output cap hit) |
| Huge command output OOMs the host agent | unbounded `stdout=...` capture | spool-bounded reads, hard byte cap, `truncated=True` flag |
| Docker exec stream mixes frame headers into output | leaks `\x01\x00...` bytes into agent context | proper 8-byte multiplexed-frame parsing (stdout+stderr demux), raw-stream fallback |
| Agent tools need a full filesystem API | hand-roll read/write/edit/grep | implement **one** method (`execute`) — inherits the rest from official `BaseSandbox`, plus tar-piped fast paths for upload/download |
| Fleet of build workers on remote machines | localhost daemon only | `docker_host="ssh://user@build-01"` / `tcp://...` — same API, remote engine |
| Orphaned execs when the caller gives up | processes linger in the container | exec ledger + `kill_active_execs()` graceful sweep on teardown |
| Sandbox runs as root with all capabilities | implicit | secure-by-default: `cap_drop=ALL`, `no-new-privileges`, optional `read_only_rootfs`+tmpfs, pids limit; opt into `privileged` only when you truly need it (e.g. nested Docker) |

## Design lineage

Merges two schools:

* **Protocol school** (`deepagents-docker-backend-sandbox`): subclass the official
  `BaseSandbox`, inherit all file ops from `execute()`, clean
  `timeout=0 → unbounded` semantics, `exit 124` convention.
* **Production school** (a compile platform's DockerBackend): the timeout,
  OOM, truncation, frame-parsing, remote-host and lifecycle hardening above.

## Features

* `SandboxBackendProtocol` compliant — drop into `create_deep_agent(backend=...)`
* Full container lifecycle: create/start/inspect/kill/remove, image auto-pull
* `RuntimeConfig`: image, workdir, mem/cpu/pids/shm limits, network mode,
  bind mounts, environment, user, privileged escape hatch
* File transport via `put_archive`/`get_archive` (no in-container helper
  daemon, no open ports, no extra attack surface)
* Works with local and remote (`ssh://`, `tcp://`) Docker engines
* Zero framework glue: no LangChain imports in the runtime layer; the
  backend layer is ~130 lines

## Install

```bash
pip install deepagents-docker-backend
```

Requires Python ≥3.10, a reachable Docker daemon (local or remote).

## Configuration cheat-sheet

```python
DockerSandbox.create(
    image="loongnix-build:23.2",   # anything on the engine; auto-pulled
    docker_host="ssh://root@build-01",
    workdir="/workspace",
    mem_limit="8g", nano_cpus=4_000_000_000, shm_size="1g",
    network="bridge",              # "none" for hermetic builds
    volumes={"/abs/host/dir": {"bind": "/mnt/data", "mode": "rw"}},
    default_timeout=3600,          # per-execute override via timeout=
    max_output_bytes=1_048_576,
)
```

## How execution works

```
execute(cmd, timeout=T)
  └─ api.exec_create(["/bin/sh","-c", f"timeout -k {grace} {T} bash -c <cmd>"])
       └─ exec_start(socket=True) → demux multiplexed frames → bounded read
            └─ wall-clock deadline kill_active_execs() [second belt]
  └─ exec_inspect → exit code; OOM disambiguation via inspect flags
```

## Tests

`tests/test_live.py` runs **12 live assertions against a real daemon**
(protocol compliance, exit codes, timeout, truncation, file round-trip,
ls/grep, lifecycle). `pytest tests/ -q` — skipped automatically without Docker.

## License

MIT
