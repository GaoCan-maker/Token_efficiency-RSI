import hashlib
import json
import re
from pathlib import Path

ROOT = Path.cwd()
CACHE = ROOT / "cache/tb21-verifier"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    path = CACHE / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def check_cache(profiles, tasks):
    """Fail before spending model tokens on a corrupt or stale local cache."""
    checked = set()
    for name, profile in profiles.items():
        if (
            name not in tasks
            or digest(Path(tasks[name]["path"]) / "tests/test.sh") != profile["script"]
        ):
            raise ValueError("checker changed: " + name)
        for kind, sha256 in profile.items():
            if kind == "script" or sha256 in checked:
                continue
            if not re.fullmatch("[a-f0-9]{64}", sha256) or digest(CACHE / sha256) != sha256:
                raise ValueError(f"invalid verifier cache: {name}/{kind}")
            checked.add(sha256)


archive = ROOT / "cache/uv/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-gnu.tar.gz"
sha = "2cf10babba653310606f8b49876cfb679928669e7ddaa1fb41fb00ce73e64f66"


def terminal_config():
    if hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
        raise ValueError("uv cache checksum mismatch")
    env = {
        "import_path": "infra.runtime:TerminalDocker",
        "delete": True,
        "mounts": [
            {
                "type": "bind",
                "source": str(archive.parent),
                "target": "/opt/he-uv-dist",
                "read_only": True,
            }
        ],
    }
    verifier = {
        "env": {"UV_DOWNLOAD_URL": "file:///opt/he-uv-dist"},
        "import_path": "infra.verifier:CachedVerifier",
    }
    return env, verifier


def dependency_failure(trial, *, expect_pytest=False):
    log = trial / "verifier/test-stdout.txt"
    if not log.is_file():
        return "missing pytest output" if expect_pytest else None
    text = log.read_text(errors="replace")
    if "test_pyknotid_repository_tests" in text and re.search(
        r"ERROR: file or directory not found: /tmp/[^/\s]+/tests\b", text
    ):
        return "pyknotid test repository missing"
    report = log.parent / "ctrf.json"
    if expect_pytest and report.is_file():
        try:
            count = json.loads(report.read_text())["results"]["summary"]["tests"]
            if not isinstance(count, int) or count < 1:
                return "no tests collected"
        except (KeyError, TypeError, ValueError):
            return "invalid pytest report"
        return None
    if "test session starts" in text and not expect_pytest:
        return None
    for msg in (
        "python-build-standalone/releases/download/",
        "error: Request failed after",
        "error: Failed to download",
        "error: Failed to fetch",
        "error: No solution found",
        "uvx: not found",
        "ERROR: Could not find a version that satisfies the requirement",
        "ERROR: No matching distribution found for",
        "uvx: command not found",
        "uv: command not found",
        "pytest: command not found",
        "No module named pytest",
        "failed to download https://github.com/astral-sh/uv",
        "Failed to fetch: https://pypi.org",
        "Failed to download and build",
        "Failed to download \x60pytest",
    ):
        if msg in text:
            return msg
    if expect_pytest:
        return "pytest did not produce a test report"
    return None


# Older uv installers use INSTALLER_DOWNLOAD_URL. The common mirror
# variable lets each original script request the version it specifies.
def terminal_pool_config():
    path = ROOT / "cache/uv"
    for version, s in {
        "0.7.13": "909278eb197c5ed0e9b5f16317d1255270d1f9ea4196e7179ce934d48c4c2545",
        "0.9.5": sha,
        "0.9.7": "b26fcc8dfa1c39b5a5613445af3be3eefda45d9a39359bee271eafe34913583e",
        "0.14.0": "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9",
    }.items():
        f = path / "astral-sh/uv/releases/download" / version / archive.name
        if hashlib.sha256(f.read_bytes()).hexdigest() != s:
            raise ValueError(f"uv {version} cache checksum mismatch")
    return (
        {
            "import_path": "infra.runtime:TerminalDocker",
            "delete": True,
            "mounts": [
                {
                    "type": "bind",
                    "source": str(path),
                    "target": "/opt/he-uv-dist",
                    "read_only": True,
                }
            ],
        },
        {"env": {"UV_INSTALLER_GITHUB_BASE_URL": "file:///opt/he-uv-dist"}},
    )
