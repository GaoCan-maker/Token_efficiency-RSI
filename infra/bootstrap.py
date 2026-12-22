"""Freeze initial agent and prepare an offline tmux bundle for Linux/x86-64 containers."""

import importlib.metadata
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from rsi.storage import tree
from rsi.storage import write as save

Path("locks").mkdir(exist_ok=True)
site = Path(sys.prefix) / "lib/python3.12/site-packages"
src = site / "harbor/agents/terminus_2"
dst = Path("harnesses/H0/agent_impl")
assert importlib.metadata.version("harbor") == "0.25.0"
if not dst.exists():
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for py in dst.glob("*.py"):
        py.write_text(py.read_text().replace("from harbor.agents.terminus_2.", "from ."))
    shutil.copy2(next(site.glob("harbor-*.dist-info/licenses/LICENSE")), dst.parent / "LICENSE")
for f in src.rglob("*"):
    if f.is_file() and "__pycache__" not in f.parts:
        assert (
            f.read_bytes().replace(b"from harbor.agents.terminus_2.", b"from .")
            == (dst / f.relative_to(src)).read_bytes()
        )
save(
    Path("locks/seed.json"),
    dict(release="harbor 0.25.0", path=str(dst), sha256=tree(dst), imports="relative"),
)
for tag in ["meta-harness", "ahe", "ours", "ours-full"]:
    (Path("runs") / tag).mkdir(exist_ok=True, parents=True)
file = Path("locks/tmux-linux-amd64.tar.gz")
if not file.exists():
    libs = set()
    for line in subprocess.check_output(["ldd", "/usr/bin/tmux"], text=True).splitlines():
        libs.update(s for s in line.split() if s.startswith("/"))
    with tarfile.open(file, "w:gz", dereference=True) as tf:
        tf.add("/usr/bin/tmux", "bin/tmux")
        for p in sorted(libs):
            tf.add(p, "lib/" + Path(p).name)
        for name in [
            "xterm",
            "xterm-256color",
            "screen",
            "screen-256color",
            "tmux",
            "tmux-256color",
            "linux",
            "dumb",
        ]:
            p = Path("/usr/share/terminfo") / name[0] / name
            if p.exists():
                tf.add(p, "ti/" + name[0] + "/" + name)
print("Seed", tree(dst), "tmux bundle bytes", file.stat().st_size)
