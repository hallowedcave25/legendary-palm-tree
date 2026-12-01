"""Check third-party packages before anything imports them.

Uses only the standard library, so it works even when nothing is installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys

MIN_PYTHON = (3, 10)

# (module name used in `import`, package name used by pip)
CORE_PACKAGES = (
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("matplotlib", "matplotlib"),
)
GUI_PACKAGES = (
    ("flet", "flet"),
)


def missing_packages(include_gui: bool = True) -> list[str]:
    wanted = CORE_PACKAGES + (GUI_PACKAGES if include_gui else ())
    return [pip_name for module, pip_name in wanted if importlib.util.find_spec(module) is None]


def _ask_yes_no(question: str) -> bool:
    try:
        answer = input(f"{question} [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("", "y", "yes")


def _pip_install(packages: list[str]) -> bool:
    command = [sys.executable, "-m", "pip", "install", *packages]
    print(f"\nRunning: {' '.join(command)}\n")
    try:
        result = subprocess.run(command, check=False)
    except OSError as exc:
        print(f"Could not start pip: {exc}")
        return False
    return result.returncode == 0


def _fail(packages: list[str], reason: str) -> None:
    lines = [
        "",
        f"ERROR: {reason}",
        "Missing packages:",
        *[f"  - {p}" for p in packages],
        "",
        "Install them manually, then run main.py again:",
        f"  {sys.executable} -m pip install {' '.join(packages)}",
        "",
    ]
    print("\n".join(lines), file=sys.stderr)
    sys.exit(1)


def ensure_dependencies(include_gui: bool = True) -> None:
    """Exit with a clear message if Python is too old or packages are missing."""
    if sys.version_info < MIN_PYTHON:
        print(f"ERROR: Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is needed "
              f"(this is {sys.version.split()[0]}).", file=sys.stderr)
        sys.exit(1)

    missing = missing_packages(include_gui)
    if not missing:
        return

    print("\nWARNING: some required packages are not installed:")
    for name in missing:
        print(f"  - {name}")
    print("\nYou can install them yourself and run main.py again,")
    print("or let this script install them now.")

    if not _ask_yes_no("Install the missing packages automatically?"):
        _fail(missing, "Required packages are missing and automatic install was declined.")

    if not _pip_install(missing):
        _fail(missing, "Automatic install failed (see pip's message above).")

    importlib.invalidate_caches()
    still_missing = missing_packages(include_gui)
    if still_missing:
        _fail(still_missing, "Packages were installed but still cannot be found. "
                             "Restart main.py; if it persists, install them manually.")
    print("All packages installed.\n")
