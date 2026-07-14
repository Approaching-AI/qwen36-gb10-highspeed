from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time
from typing import Literal
from urllib.request import urlopen


def runtime_environment(
    image_ref: str,
    main: Path,
    draft: Path,
    run_dir: Path,
) -> dict[str, str]:
    for path in (main, draft):
        if not path.is_dir():
            raise FileNotFoundError(path)
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "IMAGE_REF": image_ref,
        "MAIN_MODEL_DIR": str(main.resolve()),
        "DRAFT_MODEL_DIR": str(draft.resolve()),
        "RUN_DIR": str(run_dir.resolve()),
    }


def compose_command(
    compose_file: Path,
    project: str,
    action: Literal["up", "down"],
) -> list[str]:
    base = [
        "docker",
        "compose",
        "-p",
        project,
        "-f",
        str(compose_file),
    ]
    if action == "up":
        return base + ["up", "-d", "--remove-orphans"]
    if action == "down":
        return base + ["down", "--remove-orphans"]
    raise ValueError(f"unsupported Compose action: {action}")


def start(
    compose_file: Path,
    project: str,
    env: dict[str, str],
    health_url: str,
    timeout: int = 900,
) -> None:
    subprocess.run(
        compose_command(compose_file, project, "up"),
        check=True,
        env=os.environ | env,
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"service did not become healthy: {health_url}")


def stop(
    compose_file: Path,
    project: str,
    env: dict[str, str],
) -> None:
    subprocess.run(
        compose_command(compose_file, project, "down"),
        check=False,
        env=os.environ | env,
    )
