"""Harbor's original shared verifier, with isolated, verifier-only dependency staging."""

import asyncio
import re
import secrets

from harbor.verifier.verifier import Verifier

from .grading import CACHE, dependency_failure, digest, manifest

# Keep package indexes, git routing and the installer local to the grader process.
# The task image, test.sh, test code and agent environment are unchanged.
PREPARE = r"""
set -eu
cd "$1"
if [ -f regression.zip ]; then
    mkdir -p fixture
    cat > fixture/sitecustomize.py <<'EOF'
import sys
from pathlib import Path

if Path(sys.argv[0]).name == "pytest":
    import urllib.request as request

    class FixtureCache(request.BaseHandler):
        def default_open(self, req):
            url = "https://github.com/davidwagner/html-sanitizer-testbed/archive/refs/heads/master.zip"
            if req.full_url == url and req.get_method() == "GET":
                archive = Path(__file__).resolve().parents[1] / "regression.zip"
                response = self.parent.open(archive.as_uri())
                response.code, response.msg = 200, "OK"
                return response

    request.install_opener(request.build_opener(FixtureCache()))
EOF
fi
if [ -d apt ]; then
    mkdir -p lists/partial
    echo "deb [trusted=yes] file:$PWD/apt ./" > sources.list
    cat > apt.conf <<EOF
Dir::Etc::sourcelist "$PWD/sources.list";
Dir::Etc::sourceparts "-";
Dir::State::lists "$PWD/lists";
Acquire::Languages "none";
DPkg::Lock::Timeout "30";
EOF
fi
if [ -f install.sh ] || [ -d wheels ]; then
    cat > cache.bash <<'EOF'
# A previous process in the task container may still own dpkg, or have
# interrupted it. Never remove locks, kill processes or configure pending packages.
if [ -d "$HE_STAGE/apt" ]; then
    he_unpack_tools() {
        local pkg prefix="$HE_STAGE/unpacked" lib="$HE_STAGE/unpacked/usr/lib/x86_64-linux-gnu"
        echo "grader: using private packages from verified local cache" >&2
        mkdir -p "$prefix" || return 1
        for pkg in "$HE_STAGE"/apt/*.deb; do
            dpkg-deb -x "$pkg" "$prefix" || return 1
        done
        export PATH="$prefix/usr/bin:$PATH"
        export LD_LIBRARY_PATH="$lib:$lib/pulseaudio:$lib/blas:$lib/lapack:$prefix/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        curl --version >/dev/null || return 1
        if [ "$#" -gt 3 ]; then
            ffmpeg -version >/dev/null || return 1
        fi
    }
    apt-get() {
        local rc
        command apt-get "$@" && return 0 || rc=$?
        case "$*" in
            'install -y curl'|'install -y curl ffmpeg libsm6 libxext6')
                # A non-errexit test.sh would otherwise continue with missing libraries.
                he_unpack_tools "$@" || exit "$rc" ;;
            *) return "$rc" ;;
        esac
    }
fi
curl() {
    if [ "$#" = 2 ] && [ "$2" = https://astral.sh/uv/0.9.5/install.sh ]; then
        cat "$HE_STAGE/install.sh"
    elif [ "$#" = 4 ] && [ "$1" = -L ] && [ "$2" = -o ] && [ "$3" = mobile_sam.pt ] &&
        [ "$4" = https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt ]; then
        command curl -L -o "$3" "file://$HE_STAGE/mobile_sam.pt"
    else
        command curl "$@"
    fi
}
if [ -f "$HE_STAGE/mobile_sam.pt" ]; then
    uvx() {
        local -a args=()
        local arg
        for arg in "$@"; do
            if [ "$arg" = git+https://github.com/ChaoningZhang/MobileSAM.git@34bbbfdface3c18e5221aa7de6032d7220c6c6a1 ]; then
                arg="$HE_STAGE/wheels/mobile_sam-1.0-py3-none-any.whl"
            fi
            args+=("$arg")
        done
        command uvx "${args[@]}"
    }
elif [ ! -f "$HE_STAGE/install.sh" ] && [ -d "$HE_STAGE/python" ]; then
    # A nested uv sync may need the agent's own project dependencies.
    uvx() { command uvx --no-index --offline --find-links "$HE_STAGE/wheels" "$@"; }
fi
EOF
fi
for archive in cpython-*.tgz; do
    [ -f "$archive" ] || continue
    target="python/$(basename "$archive" .tgz)"
    mkdir -p "$target"
    tar -xzf "$archive" -C "$target" --strip-components=1
    "$target/bin/python3" -V
done
if [ -f pyknotid.bundle ]; then
    git clone -q --bare pyknotid.bundle repo.git
    git --git-dir=repo.git cat-file -e 0.5.3:tests
elif [ -d repo.git ]; then
    mkdir -p repo.git/refs
    # Some images install Git in test.sh. The packer has checked the commit
    # and the archive digest was verified before extracting the repository.
    if command -v git >/dev/null; then
        git --git-dir=repo.git rev-parse --verify 'HEAD^{commit}'
    fi
fi
"""


def options(profile, dest):
    env = {"UV_HTTP_RETRIES": "3", "UV_HTTP_TIMEOUT": "45", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    if "installer" in profile or ("python" in profile and "wheels" in profile):
        env.update(BASH_ENV=dest + "/cache.bash", HE_STAGE=dest)
    if "apt" in profile:
        env["APT_CONFIG"] = dest + "/apt.conf"
        env["DEBIAN_FRONTEND"] = "noninteractive"
    if "regression" in profile:
        env["PYTHONPATH"] = dest + "/fixture"
        env["PYTHONUNBUFFERED"] = "1"
    if "python" in profile:
        env["UV_PYTHON_INSTALL_DIR"] = dest + "/python"
    if "wheels" in profile:
        if "python" in profile and "installer" in profile:
            env.update(UV_NO_INDEX="1", UV_FIND_LINKS=dest + "/wheels", UV_OFFLINE="1")
        elif "python" not in profile:
            env.update(PIP_NO_INDEX="1", PIP_FIND_LINKS=dest + "/wheels")
    if "git" in profile:
        env.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0=f"url.file://{dest}/repo.git.insteadOf",
            GIT_CONFIG_VALUE_0="https://github.com/SPOCKnots/pyknotid.git",
        )
    for key, url in (
        ("ocaml", "https://github.com/sadiqj/ocaml/"),
        ("fasttext", "https://github.com/facebookresearch/fastText.git"),
    ):
        if key in profile:
            env.update(
                GIT_CONFIG_COUNT="1",
                GIT_CONFIG_KEY_0=f"url.{dest}/repo.git.insteadOf",
                GIT_CONFIG_VALUE_0=url,
            )
    return env


async def ensure_verifier_cwd(environment, logs):
    """Check the image workdir after handoff, before running any grader commands."""
    probe = await environment.exec(command=":", user="root")
    if not probe.return_code:
        return
    error = f"{probe.stderr or ''}\n{probe.stdout or ''}"
    if not (
        "OCI runtime exec failed" in error
        and 'chdir to cwd ("/app") set in config.json failed: no such file or directory' in error
    ):
        raise RuntimeError(f"verifier workdir probe failed: {error[-500:]}")

    # Only an empty directory may be recreated. Never follow a link, replace
    # a file, restore the original task inputs or re-run the agent.
    repair = await environment.exec(
        command="test ! -L /app && test ! -e /app && /bin/mkdir -m 0755 -- /app",
        cwd="/",
        user="root",
    )
    if repair.return_code:
        raise RuntimeError("could not safely recreate missing verifier workdir /app")
    check = await environment.exec(command='test "$PWD" = /app', user="root")
    if check.return_code:
        raise RuntimeError("verifier workdir /app still unavailable after mkdir")
    (logs / "workdir-recovery.txt").write_text(
        "Docker could not enter /app. Recreated empty /app after agent exit.\n"
    )


async def stage(environment, profile, dest):
    async def run(command):
        result = await environment.exec(command=command, user="root")
        if result.return_code:
            raise RuntimeError(
                "verifier cache preparation failed: " + str(result.stderr or result.stdout)[-500:]
            )

    await run(f"mkdir -m 755 {dest}")
    for name, sha in profile.items():
        if name == "script":
            continue
        if not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("invalid verifier layer digest")
        archive = f"{dest}/{sha}.tar"
        await environment.upload_file(CACHE / sha, archive)
        await run(
            f"cd {dest} && echo '{sha}  {archive}' | sha256sum -c - && tar xf {archive} && rm -- {archive}"
        )
    await run(f"set -- {dest}\n" + PREPARE)


class CachedVerifier(Verifier):
    def __init__(self, *, pinned_profile=None, **kwargs):
        super().__init__(**kwargs)
        self.pinned_profile = pinned_profile

    async def _grade(self, logs):
        try:
            return await super().verify()
        except asyncio.CancelledError:
            # Harbor normally copies the verifier log only after the command returns.
            # Preserve a bounded diagnostic before the container is torn down.
            try:
                async with asyncio.timeout(4):
                    partial = await self.environment.exec(
                        command="tail -c 8192 /logs/verifier/test-stdout.txt",
                        user="root",
                        timeout_sec=3,
                    )
                (logs / "interrupted.txt").write_text(
                    (partial.stdout or partial.stderr or "No output available")[-8192:]
                )
            except Exception as exc:
                self.logger.debug("Could not collect partial grader output: %s", type(exc).__name__)
            raise

    async def verify(self):
        script = self.task.paths.tests_dir / "test.sh"
        name = script.parent.parent.name
        profile = self.pinned_profile
        if profile is None:
            profile = manifest().get(name)
        if profile and digest(script) != profile["script"]:
            raise ValueError("verifier cache mismatch: " + name)
        logs = self.trial_paths.verifier_dir
        logs.mkdir(parents=True, exist_ok=True)
        if not profile:
            await ensure_verifier_cwd(self.environment, logs)
            return await self._grade(logs)
        # Retry only the setup. No agent call, test or scored trial is replayed here.
        for n in range(3):
            dest = "/tmp/he-grader-" + secrets.token_hex(12)
            try:
                await ensure_verifier_cwd(self.environment, logs)
                await stage(self.environment, profile, dest)
                break
            except (OSError, RuntimeError) as exc:
                (logs / f"staging-{n}.txt").write_text(str(exc))
                if n == 2:
                    raise
                await asyncio.sleep(2**n)
        self.override_env.update(options(profile, dest))
        (logs / "staging.txt").write_text(" ".join(sorted(profile)) + "\n")
        for n in range(3):
            result = await self._grade(logs)
            if result.rewards.get("reward") != 0:
                return result
            reason = dependency_failure(self.trial_paths.trial_dir)
            output = logs / "test-stdout.txt"
            if not reason or n == 2 or (logs / "ctrf.json").exists() or not output.is_file():
                return result
            text = output.read_text(errors="replace")
            # Only a demonstrable bootstrap failure is retryable. Do not give the
            # agent another chance, nor retry a failed assertion or a test timeout.
            if "test session starts" in text or re.search(r"(?m)^(FAILED |ERROR tests/)", text):
                return result
            (logs / f"bootstrap-{n}.txt").write_text(text)
            await asyncio.sleep(2**n)
        raise AssertionError("unreachable")
