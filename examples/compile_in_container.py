"""End-to-end example: a deep agent whose whole world is a Docker container."""

import os

from deepagents_docker_backend import DockerSandbox, RuntimeConfig

# 1. Sandbox posture tuned for compiling C projects in an isolated net.
sandbox = DockerSandbox.create(
    config=RuntimeConfig(
        image=os.environ.get("DDS_DEMO_IMAGE", "loongnix-build:23.2"),
        workdir="/workspace",
        network="none",                    # hermetic build; flip to bridge for downloads
        mem_limit="8g",
        nano_cpus=8_000_000_000,           # 8 cores
        default_timeout=1800,
    ),
)

# 2. Hand the agent a project (tar-piped, no helper daemon).
sandbox.upload_files([
    ("/workspace/hello.c", b'#include <stdio.h>\nint main(){puts("hi");return 0;}\n'),
])

# 3. (Optional) wire into an actual deep agent:
#     from deepagents import create_deep_agent
#     agent = create_deep_agent(model=llm, backend=sandbox)
#     agent.invoke({"messages": [{"role": "user", "content": "build hello.c and run it"}]})

# Direct backend use demonstrates what the agent tools would do:
resp = sandbox.execute("echo 'build-ok' > /workspace/out.txt && cat /workspace/out.txt")
print(resp.exit_code, repr(resp.output), "truncated:", resp.truncated)

# Timeout semantics: process dies inside the container, not just the socket wait.
slow = sandbox.execute("sleep 60", timeout=2)
print("timed out run ->", slow.exit_code, slow.output.strip())

sandbox.close()
