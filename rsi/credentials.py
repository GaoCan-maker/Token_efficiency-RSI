"""Resolve the DeepSeek credential on the host. Never source a shell or export other keys."""

import os
import re
import shlex
from pathlib import Path


class KeyUnavailable(RuntimeError):
    pass


def deepseek_key():
    value = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if value:
        return value
    override = os.environ.get("RSI_DEEPSEEK_ENV_FILE")
    path = (
        Path(override).expanduser()
        if override
        else Path.home() / ".config" / "token-efficiency-rsi" / "deepseek.env"
    )
    try:
        # Accept a literal assignment, optionally quoted or prefixed by export.
        # Ignore all other names, even if they are set in the same project file.
        with path.open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                match = re.fullmatch(r"\s*(?:export\s+)?DEEPSEEK_API_KEY\s*=\s*(.*?)\s*", line)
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
        "Set DEEPSEEK_API_KEY or use a readable RSI_DEEPSEEK_ENV_FILE with a literal DEEPSEEK_API_KEY"
    )
