"""Store a Beijing Model Studio pay-as-you-go key without echoing it or using shell history."""

import os
import sys
from getpass import getpass
from pathlib import Path


def main():
    if not sys.stdin.isatty():
        sys.exit("Use an interactive SSH terminal.")
    dest = Path.home() / ".config/token-efficiency-rsi/dashscope.env"
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        sys.exit("dashscope.env already exists. No changes made.")
    key = getpass("Beijing DashScope pay-as-you-go API key (hidden): ").strip()
    if (
        not key.startswith("sk-")
        or key.startswith("sk-sp-")
        or not all(c.isalnum() or c in "-_" for c in key)
    ):
        sys.exit("Expected a regular Model Studio API key. Nothing saved.")
    os.umask(0o077)
    with dest.open("x", encoding="utf-8") as f:
        f.write("DASHSCOPE_API_KEY=" + key + "\n")
    print("Saved dashscope.env for this user. No model request was sent.")


if __name__ == "__main__":
    main()
