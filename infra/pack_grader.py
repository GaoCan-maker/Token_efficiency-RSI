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
REPOS = {
    "fix-ocaml-gc": ("ocaml", "356d558bf89552ed9229253ec4135c691234f060"),
    "train-fasttext": ("fasttext", "1142dc4c4ecbc19cc16eee5cdd28472e689267e6"),
}
SAM_COMMIT = "34bbbfdface3c18e5221aa7de6032d7220c6c6a1"
SAM_WEIGHT = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
REGRESSION_ZIP = "2d6b6599de34df3ebfc76cdbc9f530cb12afcf4cf397f754b077534d0089d287"
LATEX_DEB = "abab46588cb0071216b440e2f7b1daaba57d768b1e8974e42c0b5a12f1c7b1d0"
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


def repository(src, name, commit):
    """Keep just local objects and refs, never host Git config, credentials or hooks."""
    repo = src / (name + ".git")
    git = ["git", "--git-dir=" + str(repo)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != commit:
        raise ValueError(f"unexpected {name} revision")
    subprocess.run([*git, "fsck", "--no-dangling"], check=True)
    files = {n: repo / n for n in ("HEAD", "packed-refs", "shallow") if (repo / n).is_file()}
    for folder in ("refs", "objects"):
        for p in (repo / folder).rglob("*"):
            rel = p.relative_to(repo).as_posix()
            if p.is_file() and not rel.startswith("objects/info/"):
                files[rel] = p
    return pack({"repo.git/" + n: p for n, p in files.items()})


def wheels(src, script, version, task_name):
    pins = re.findall(r"(?:-w |--with )(\S+)", script)
    pip = re.findall(r"^(?:uv )?pip install (.+)", script, re.M)
    if task_name == "sam-cell-seg":
        ref = "git+https://github.com/ChaoningZhang/MobileSAM.git@${COMMIT_HASH}"
        if f"COMMIT_HASH='{SAM_COMMIT}'" not in script or ref not in pins:
            raise ValueError("MobileSAM source changed")
        pins[pins.index(ref)] = "mobile-sam==1.0"
    if not pins and len(pip) == 1:
        pins = [p for p in pip[0].split() if not p.startswith("-")]
    if not pins or not all(re.fullmatch(r"[\w.-]+==[\w.]+", p) for p in pins):
        return None
    private = src / "packages/tasks" / task_name
    if "--index " in script and not private.is_dir():
        return None
    dirs = (
        [private]
        if private.is_dir()
        else [src / "packages/core", src / "packages" / ("cp" + version.replace(".", ""))]
    )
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
    if proc.returncode and private.is_dir():
        raise ValueError(f"Unresolved private wheels for {task_name}: {proc.stderr[-500:]}")
    if proc.returncode:
        return None
    resolved = set(proc.stdout.strip().lower().replace("_", "-").splitlines())
    files = {}
    packed = set()
    for directory in dirs:
        for p in directory.glob("*.whl"):
            name, v, *_ = p.name.split("-")
            key = (name + "==" + v).lower().replace("_", "-")
            if key in resolved:
                packed.add(key)
                files["wheels/" + p.name] = p
    if resolved != packed:
        raise ValueError(f"Missing resolved wheels for {task_name}: {resolved - packed}")
    if task_name == "sam-cell-seg":
        if "wheels/mobile_sam-1.0-py3-none-any.whl" not in files:
            raise ValueError("Missing pinned MobileSAM wheel")
        if digest(private / "mobile_sam.pt") != SAM_WEIGHT:
            raise ValueError("MobileSAM weights changed")
        files["mobile_sam.pt"] = private / "mobile_sam.pt"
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
    folders = [src / group / base.replace(":", "-") for group in ("apt", "apt-tools", "apt-extra")]
    if task.name == "overfull-hbox":
        # The Python fixture reinstalls this package after test.sh has installed curl.
        folders = [src / "apt-tasks" / task.name]
        if digest(folders[0] / "texlive-latex-base_2023.20240207-1_all.deb") != LATEX_DEB:
            raise ValueError("TeX Live package changed")
        apt.append("texlive-latex-base")
    for folder in folders:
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
    if task.name == "overfull-hbox" and "apt" not in result:
        raise ValueError("Missing TeX Live package index")
    if task.name == "filter-js-from-html":
        fixture = src / "downloads/regression.zip"
        if digest(fixture) != REGRESSION_ZIP:
            raise ValueError("HTML regression data changed")
        result["regression"] = pack({"regression.zip": fixture})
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
    if wheel := wheels(src, script, version, task.name):
        result["wheels"] = wheel
    if task.name in REPOS:
        name, commit = REPOS[task.name]
        result[name] = repository(src, name, commit)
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
