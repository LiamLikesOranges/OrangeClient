
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build"
SPEC_DIR = ROOT / "installer_build"
APP_NAME = "OrangeGlasses"

# Expected files beside this script.
CLIENT_CANDIDATES = (
    "client.py",
    "orange_client.py",
    "OrangeGlasses.py",
    "app.py",
)

REQUIRED_MODULES = (
    "sample.py",
    "model.py",
    "tokenizer.py",
)


def fail(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def find_client() -> Path:
    for name in CLIENT_CANDIDATES:
        candidate = ROOT / name
        if candidate.is_file():
            return candidate

    found = [
        p.name for p in ROOT.glob("*.py")
        if p.name not in {"build_installer.py", *REQUIRED_MODULES}
    ]

    fail(
        "Could not identify the Tkinter client script.\n"
        f"Looked for: {', '.join(CLIENT_CANDIDATES)}\n"
        f"Other Python files found: {found or 'none'}\n"
        "Edit CLIENT_CANDIDATES in this script to match your filename."
    )


def check_files(client: Path) -> None:
    missing = [
        name for name in REQUIRED_MODULES
        if not (ROOT / name).is_file()
    ]

    if missing:
        fail(
            "Required inference files are missing beside build_installer.py: "
            + ", ".join(missing)
        )

    if not client.is_file():
        fail(f"Client script not found: {client}")


def ensure_pyinstaller() -> None:
    if importlib.util.find_spec("PyInstaller") is not None:
        return

    print("\nInstalling PyInstaller into the current Python environment...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "pyinstaller"],
        check=True,
    )


def clean_build() -> None:
    for path in (DIST_DIR, BUILD_DIR, SPEC_DIR):
        if path.exists():
            print(f"Removing old build directory: {path}")
            shutil.rmtree(path)


def build(client: Path) -> Path:
    executable = DIST_DIR / APP_NAME / f"{APP_NAME}.exe"

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        APP_NAME,
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        "--specpath",
        str(SPEC_DIR),
        "--paths",
        str(ROOT),
        "--hidden-import",
        "sample",
        "--hidden-import",
        "model",
        "--hidden-import",
        "tokenizer",
        str(client),
    ]

    print("\nBuilding the OrangeGlasses application...")
    print("Command:", subprocess.list2cmdline(command))
    subprocess.run(command, cwd=ROOT, check=True)

    if not executable.is_file():
        fail(
            "PyInstaller finished, but the expected executable was not found: "
            f"{executable}"
        )

    return executable


def main() -> None:
    if sys.platform != "win32":
        fail("Run this build script on Windows.")

    client = find_client()
    check_files(client)

    print("=" * 58)
    print("ORANGEGLASSES WINDOWS CLIENT BUILDER")
    print("=" * 58)
    print(f"Project directory : {ROOT}")
    print(f"Client script     : {client.name}")
    print("Inference modules  : sample.py, model.py, tokenizer.py")
    print("PyTorch bundled    : No")
    print("Model weights      : No")
    print("Datasets           : No")

    ensure_pyinstaller()
    clean_build()
    executable = build(client)

    print("\n" + "=" * 58)
    print("BUILD COMPLETED")
    print("=" * 58)
    print(f"Application: {executable}")
    print(f"Application folder: {executable.parent}")
    print(
        "\nIMPORTANT:\n"
        "- This build does not bundle PyTorch.\n"
        "- It does not yet configure the app to launch through "
        "your separate runtime environment.\n"
        "- Do not distribute this build as the final installer until "
        "runtime launching and model/tokenizer selection are wired up."
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(
            f"\nBuild command failed with exit code {exc.returncode}.",
            file=sys.stderr,
        )
        raise SystemExit(exc.returncode)
