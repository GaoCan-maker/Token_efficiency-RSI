"""Build immutable terminal task images once across independent controllers."""

import asyncio
import fcntl
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from .cleanup import ROOT

LABEL = "io.token-efficiency-rsi.build"


def build_key(context, bases):
    """Include all build inputs, permissions and the pinned local base image IDs."""
    if not (context / "Dockerfile").is_file():
        raise ValueError("missing terminal task Dockerfile")
    h = hashlib.sha256(json.dumps(["terminal-v1", bases], sort_keys=True).encode())
    for path in sorted(context.rglob("*")):
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError("unexpected file type in task image context")
        h.update(path.relative_to(context).as_posix().encode() + b"\0")
        h.update(mode.to_bytes(4, "big"))
        if stat.S_ISREG(mode):
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def base_refs(context):
    # Both locked terminal splits use only literal FROM names, including multi-stage builds.
    content = (context / "Dockerfile").read_text(encoding="utf8")
    refs = sorted(set(re.findall(r"(?im)^\s*FROM\s+(\S+)", content)))
    locks = json.loads(Path("locks/base-images.json").read_text())
    if not refs or not set(refs) <= locks.keys():
        raise ValueError("unlocked base image in task Dockerfile")
    return {name: locks[name]["id"] for name in refs}


async def _docker(*args, lock_fd=None):
    proc = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        pass_fds=() if lock_fd is None else (lock_fd,),
        env={
            k: v
            for k, v in os.environ.items()
            if k not in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY")
        },
    )
    try:
        stdout, stderr = await proc.communicate()
    except BaseException:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
        raise
    if proc.returncode:
        raise RuntimeError(
            "docker " + args[0] + " failed: " + stderr.decode(errors="replace")[-1500:]
        )
    return stdout.decode().strip()


async def _lookup(tag, key):
    # Listing first distinguishes a cache miss from a broken daemon.
    if not await _docker("image", "ls", "--quiet", "--filter", "reference=" + tag):
        return None
    raw = await _docker(
        "image", "inspect", "--format", '{{.Id}} {{index .Config.Labels "' + LABEL + '"}}', tag
    )
    image_id, _, observed = raw.partition(" ")
    if observed != key or not re.fullmatch("sha256:[a-f0-9]{64}", image_id):
        raise RuntimeError("refusing to overwrite an image with a different owner or build key")
    return image_id


async def shared_image(context):
    bases = base_refs(context)
    key = build_key(context, bases)
    tag = "rsi-terminal:" + key
    locks = ROOT / "images"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / (key + ".lock")).open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.25)
        # Always check inside the lock. A previous builder may have just finished.
        image_id = await _lookup(tag, key)
        if image_id is None:
            current = await _docker("image", "inspect", "--format", "{{.Id}}", *bases)
            if current.splitlines() != list(bases.values()):
                raise RuntimeError("terminal base images changed since locking")
            print(f"[image] building {tag}", flush=True)
            await _docker(
                "build",
                "--quiet",
                "--pull=false",
                "--label",
                LABEL + "=" + key,
                "--tag",
                tag,
                str(context.resolve()),
                lock_fd=lock.fileno(),
            )
            image_id = await _lookup(tag, key)
            if image_id is None:
                raise RuntimeError("task image unavailable after build")
        return tag, image_id
