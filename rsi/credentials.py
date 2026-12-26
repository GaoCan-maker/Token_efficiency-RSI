"""Resolve provider credentials on the host. Never source a shell or export other keys."""

import os
import re
import shlex
from pathlib import Path


class KeyUnavailable(RuntimeError):
    pass


def deepseek_key():
    return _key("DEEPSEEK_API_KEY", "RSI_DEEPSEEK_ENV_FILE", "deepseek.env")


def dashscope_key():
    return _key("DASHSCOPE_API_KEY", "RSI_DASHSCOPE_ENV_FILE", "dashscope.env")


def _key(name, path_env, filename):
    value = os.environ.get(name, "").strip()
    if value:
        return value
    override = os.environ.get(path_env)
    path = (
        Path(override).expanduser()
        if override
        else Path.home() / ".config" / "token-efficiency-rsi" / filename
    )
    try:
        # Accept a literal assignment, optionally quoted or prefixed by export.
        # Ignore all other names, even if they are set in the same project file.
        with path.open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                match = re.fullmatch(rf"\s*(?:export\s+)?{name}\s*=\s*(.*?)\s*", line)
                if not match:
                    continue
                fields = shlex.split(match.group(1), comments=True, posix=True)
                if (
                    len(fields) == 1
                    and fields[0]
                    and not any(c.isspace() or c in "$\x60" for c in fields[0])
                ):
                    return fields[0]
                break
    except (OSError, ValueError):
        pass
    raise KeyUnavailable(
        f"Set {name} or provide a literal {name} in {path_env} or ~/.config/token-efficiency-rsi/{filename}"
    )
