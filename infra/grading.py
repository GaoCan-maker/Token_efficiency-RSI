import hashlib
from pathlib import Path

ROOT = Path.cwd()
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
    verifier = {"env": {"UV_DOWNLOAD_URL": "file:///opt/he-uv-dist"}}
    return env, verifier


def dependency_failure(trial):
    log = trial / "verifier/test-stdout.txt"
    if not log.is_file():
        return None
    text = log.read_text(errors="replace")
    for msg in (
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
