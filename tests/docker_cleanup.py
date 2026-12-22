"""Offline Docker test for isolated cleanup, including a deliberately interrupted child."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from infra.cleanup import ROOT, register_project, trial_resources, worker_label
from infra.images import shared_image


def docker(*args):
    return subprocess.run(
        ["docker", *args], check=True, text=True, capture_output=True
    ).stdout.strip()


def child(image):
    with trial_resources() as folder:
        project = folder.name + "__env"
        register_project(project)
        label = "com.docker.compose.project=" + project
        network = docker("network", "create", "--label", label, project + "-test")
        volume = docker("volume", "create", "--label", label, project + "-test")
        container = docker(
            "run",
            "-d",
            "--pull=never",
            "--label",
            label,
            "--network",
            network,
            "-v",
            volume + ":/scratch",
            image,
            "sh",
            "-c",
            "sleep 180",
        )
        print(folder.name, container, volume, network, flush=True)
        # Exercise stale resource recovery without exiting a real run or touching its data.
        os._exit(17)


def test():
    context = Path(__file__).resolve().parent / "fixtures/he-local-shared/environment"
    tag, image_id = asyncio.run(shared_image(context))
    with trial_resources() as other:
        # This represents another approach still running while the test child dies.
        witness = docker(
            "run",
            "-d",
            "--pull=never",
            "--network",
            "none",
            "--label",
            worker_label(),
            tag,
            "sh",
            "-c",
            "sleep 180",
        )
        proc = subprocess.run([sys.executable, __file__, tag], text=True, capture_output=True)
        assert proc.returncode == 17, proc.stderr
        name, container, volume, network = proc.stdout.strip().split()
        assert (ROOT / "trials" / name).exists()
        assert docker("container", "inspect", "--format", "{{.State.Running}}", container) == "true"
        with trial_resources() as next_folder:
            assert (next_folder / "owned").exists()
            assert not (ROOT / "trials" / name).exists()
            assert not docker("container", "ls", "-aq", "--filter", "id=" + container)
            assert not docker("volume", "ls", "-q", "--filter", "name=" + volume)
            assert not docker("network", "ls", "-q", "--filter", "id=" + network)
            assert (other / "owned").exists()
            assert (
                docker("container", "inspect", "--format", "{{.State.Running}}", witness) == "true"
            )
    assert not docker("container", "ls", "-aq", "--filter", "id=" + witness)
    assert docker("image", "inspect", "--format", "{{.Id}}", tag) == image_id
    print("PASS recovered orphan resources, protected active sibling and retained the shared image")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        child(sys.argv[1])
    else:
        test()
