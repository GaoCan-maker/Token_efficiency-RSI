"""Clean a single trial, including leftovers after an interrupted controller."""

import fcntl
import os
import re
import shutil
import subprocess
import sys
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT = Path.cwd() / ".tmp" / "rsi-docker"
OWNER = "io.token-efficiency-rsi.trial"
ACTIVE_DIR = ContextVar("docker_trial_dir")
_NAME = re.compile(r"he-[0-9a-f]{24}")


def worker_label():
    return f"{OWNER}={ACTIVE_DIR.get().name}"


def register_project(name):
    """Register Harbor's exact Compose project before it can create any resources."""
    folder = ACTIVE_DIR.get()
    if not _project_of(folder.name, name):
        raise ValueError("unexpected trial Compose project")
    (folder / ("project-" + name)).touch()


def _project_of(trial, project):
    return project == trial + "__env" or bool(
        re.fullmatch(re.escape(trial) + r"__verifier__[a-z0-9_-]+", project)
    )


def _docker(*args):
    return subprocess.run(
        ["docker", *args], check=True, timeout=30, text=True, capture_output=True
    ).stdout.splitlines()


def _remove(kind, label):
    # Names of networks/containers can be reused. Act on full IDs returned by Docker.
    options = ["--no-trunc"] if kind != "volume" else []
    if kind == "container":
        options.append("--all")
    found = _docker(kind, "ls", "--quiet", *options, "--filter", "label=" + label)
    if found:
        flags = ["--force", "--volumes"] if kind == "container" else []
        _docker(kind, "rm", *flags, "--", *found)


def _release(folder):
    """Fallback after Harbor's normal teardown. Never remove images or shared caches."""
    if (
        folder.parent != ROOT / "trials"
        or not _NAME.fullmatch(folder.name)
        or folder.is_symlink()
        or not (folder / "owned").is_file()
    ):
        raise ValueError("unexpected cleanup directory")
    projects = [p.name.removeprefix("project-") for p in folder.glob("project-*")]
    errors = []
    targets = [("container", f"{OWNER}={folder.name}")]
    for project in projects:
        if not _project_of(folder.name, project):
            raise ValueError("unexpected Compose project marker")
        targets.extend(
            (kind, "com.docker.compose.project=" + project)
            for kind in ("container", "network", "volume")
        )
    for kind, label in targets:
        try:
            _remove(kind, label)
        except (OSError, subprocess.SubprocessError) as e:
            errors.append(type(e).__name__)
    if errors:
        # Preserve the marker so the next trial can retry without redoing a scored task.
        print(f"Cleanup deferred for {folder.name}: {', '.join(errors)}", file=sys.stderr)
        return
    shutil.rmtree(folder)


def reap_abandoned():
    """An open, locked directory belongs to a live trial, including other processes."""
    root = ROOT / "trials"
    for path in root.glob("he-*"):
        if not _NAME.fullmatch(path.name) or path.is_symlink() or not (path / "owned").is_file():
            continue
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (path / "owned").is_file() and os.path.samestat(os.fstat(fd), path.stat()):
                _release(path)
        finally:
            os.close(fd)


@contextmanager
def trial_resources():
    root = ROOT / "trials"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    reap_abandoned()
    folder = root / ("he-" + uuid.uuid4().hex[:24])
    folder.mkdir(mode=0o700)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        (folder / "owned").touch()
        token = ACTIVE_DIR.set(folder)
        try:
            yield folder
        finally:
            ACTIVE_DIR.reset(token)
            _release(folder)
    finally:
        os.close(fd)
