import shutil
import tempfile
import tomllib
from pathlib import Path


def offline_copy(path, root):
    """Tighten setup as well as execution. Keep all files and both grading/execution policies intact."""
    path = Path(path)
    x = Path(tempfile.mkdtemp(dir=root, prefix="static-net-")) / path.name
    shutil.copytree(path, x)
    p = x / "task.toml"
    t = p.read_text()
    for key in ["environment", "verifier.environment"]:
        header = "[" + key + "]\n"
        if t.count(header) != 1:
            raise ValueError(key)
        t = t.replace(header, header + 'network_mode = "no-network"\n')
    a = tomllib.loads(t)
    if not all(
        z["network_mode"] == "no-network"
        for z in [a["environment"], a["agent"], a["verifier"], a["verifier"]["environment"]]
    ):
        raise ValueError("must stay air gapped")
    p.write_text(t)
    return x
