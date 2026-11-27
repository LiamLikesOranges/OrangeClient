
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


APP_NAME = "OrangeGlasses"
CLIENT_CANDIDATES = (
    "client.py",
    "orange_client.py",
    "OrangeGlasses.py",
    "app.py",
)


def app_directory() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def find_runtime(root: Path) -> Path | None:
    candidates = (
        root / "runtime" / "Scripts" / "python.exe",
        root / "runtime" / "python.exe",
        root.parent / "runtime" / "Scripts" / "python.exe",
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def find_client(root: Path) -> Path | None:
    for name in CLIENT_CANDIDATES:
        candidate = root / name
        if candidate.is_file():
            return candidate

    return None


def main() -> int:
    root = app_directory()
    runtime = find_runtime(root)
    client = find_client(root)

    if runtime is None:
        print(
            f"{APP_NAME}: dedicated Python runtime not found.\n"
            "Run setup_runtime.bat or reinstall the application."
        )
        return 1

    if client is None:
        print(
            f"{APP_NAME}: client script not found.\n"
            f"Expected one of: {', '.join(CLIENT_CANDIDATES)}"
        )
        return 1

    env = os.environ.copy()
    env["ORANGEGLASSES_APP_DIR"] = str(root)

    print(f"Application directory: {root}")
    print(f"Python runtime: {runtime}")
    print(f"Client: {client}")

    try:
        result = subprocess.run(
            [str(runtime), str(client)],
            cwd=str(root),
            env=env,
            check=False,
        )
        return result.returncode
    except OSError as exc:
        print(f"Could not start {APP_NAME}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
