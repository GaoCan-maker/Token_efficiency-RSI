"""Package trusted local artifacts for the verifier. Never execute a benchmark's shell script."""

import argparse
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .grading import CACHE, digest

PYTHONS = {
    "3.13": ("3.13.9", "c0ccda275948c79996e46993c2c5476ff5cca606dee530f1dea712179131b348"),
    "3.12": ("3.12.12", "c74addcd1b033a6e4d60ead3ab47fcc995569027e01d3061c4a934f363c4a0cf"),
    "3.11": ("3.11.14", "91ab434738647ab45d630aaa02e3808bb516239beeb52f7799c12a12d1557a38"),
}
INSTALLER = "8402ab80d2ef54d7044a71ea4e4e1e8db3b20c87c7bffbc30bff59f1e80ebbd5"
PYKNOTID = "441c807dbec2ee32e1da572e24e58d52a4eb7afa"
BUILT = {}


def pack(files):
    key = tuple(sorted(files.items()))
    if key in BUILT:
        return BUILT[key]
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as stream:
        with tarfile.open(mode="w", fileobj=stream) as tar:
            for name, path in key:
                info = tar.gettarinfo(str(path), arcname=name)
                if not info.isfile():
                    raise ValueError(path)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with path.open("rb") as f:
                    tar.addfile(info, f)
    result = digest(Path(stream.name))
    os.replace(stream.name, CACHE / result)
    BUILT[key] = result
    return result


def wheels(src, script, version):
    pins = re.findall(r"(?:-w |--with )(\S+)", script)
    pip = re.findall(r"^pip install (.+)", script, re.M)
    if not pins and len(pip) == 1:
        pins = [p for p in pip[0].split() if not p.startswith("-")]
    if not pins or not all(re.fullmatch(r"[\w.-]+==[\w.]+", p) for p in pins):
        return None
    if "--index " in script or "uv pip " in script:
        return None
    dirs = [src / "packages/core", src / "packages" / ("cp" + version.replace(".", ""))]
    dirs = [p for p in dirs if p.is_dir()]
    cmd = [
        str(src / "uv"),
        "pip",
        "compile",
        "--python-version",
        version,
        "--offline",
        "--no-index",
        "--no-annotate",
        "--no-header",
        "--no-build",
    ]
    for p in dirs:
        cmd.extend(["--find-links", str(p)])
    proc = subprocess.run(
        [*cmd, "-"], input="\n".join(pins) + "\n", capture_output=True, text=True, timeout=60
    )
    if proc.returncode:
        return None
    resolved = set(proc.stdout.strip().lower().replace("_", "-").splitlines())
    files = {}
    for directory in dirs:
        for p in directory.glob("*.whl"):
            name, v, *_ = p.name.split("-")
            if (name + "==" + v).lower().replace("_", "-") in resolved:
                files["wheels/" + p.name] = p
    return pack(files) if files else None


def profile(src, task):
    path = task / "tests/test.sh"
    script = path.read_text().replace("\\\n", " ")
    base = re.findall(r"(?im)^FROM\s+(\S+)", (task / "environment/Dockerfile").read_text())[-1]
    result = {"script": digest(path)}
    if "astral.sh/uv/0.9.5/install.sh" in script:
        installer = src / "downloads/install.sh"
        if digest(installer) != INSTALLER:
            raise ValueError("uv installer changed")
        result["installer"] = pack({"install.sh": installer})
    apt = re.findall(r"\bapt-get install -y (.+)", script, re.M)
    for group in ("apt", "apt-tools", "apt-extra"):
        folder = src / group / base.replace(":", "-")
        if not apt or not (folder / "Packages").is_file():
            continue
        index = (folder / "Packages").read_text()
        packages = set(re.findall(r"^Package: (\S+)", index, re.M))
        for provided in re.findall(r"^Provides: (.+)", index, re.M):
            packages.update(item.strip().split()[0] for item in provided.split(",") if item.strip())
        if (folder / "installed").is_file():
            packages.update((folder / "installed").read_text().split())
        if set(" ".join(apt).split()) <= packages:
            result["apt"] = pack(
                {
                    "apt/" + p.name: p
                    for p in folder.iterdir()
                    if p.name == "Packages" or p.suffix == ".deb"
                }
            )
            break
    py = re.search(r"\b(?:uvx|uv venv)\b[^\n]*? -p (3\.\d+)\b", script)
    version = "3.13"
    if py:
        version = py[1]
        full, sha = PYTHONS[version]
        archive = src / "downloads" / (full + ".tgz")
        if digest(archive) != sha:
            raise ValueError("Python archive mismatch")
        result["python"] = pack({"cpython-" + full + "-linux-x86_64-gnu.tgz": archive})
    elif base.startswith("python:"):
        version = ".".join(base.split(":")[1].split("-")[0].split(".")[:2])
    if wheel := wheels(src, script, version):
        result["wheels"] = wheel
    if task.name == "build-cython-ext":
        repo = src / "pinned.git"
        git = ["git", "--git-dir=" + str(repo)]
        if (
            subprocess.check_output(
                [*git, "rev-parse", "refs/tags/0.5.3^{commit}"], text=True
            ).strip()
            != PYKNOTID
        ):
            raise ValueError("unexpected pyknotid source")
        subprocess.run([*git, "cat-file", "-e", PYKNOTID + ":tests"], check=True)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "pyknotid.bundle"
            subprocess.run([*git, "bundle", "create", str(bundle), "refs/tags/0.5.3"], check=True)
            result["git"] = pack({"pyknotid.bundle": bundle})
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("artifacts", type=Path)
    args.add_argument("tasks", type=Path, nargs="+")
    a = args.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    profiles = {p.name: profile(a.artifacts.resolve(), p) for p in a.tasks}
    tmp = CACHE / "manifest.tmp"
    tmp.write_text(json.dumps(profiles, indent=2, sort_keys=True) + "\n")
    tmp.replace(CACHE / "manifest.json")
    print(
        len(profiles),
        "profiles,",
        sum("wheels" in p for p in profiles.values()),
        "offline wheel sets",
    )


if __name__ == "__main__":
    main()
