"""Build the Canvas submission ZIP: dist/Lab8_Pinar_Aksoy_source.zip.

    python scripts/make_zip.py

Packs the project into one top folder, without the virtual environment, git
data, caches, build output and the demo video script.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "Lab8_Pinar_Aksoy_source.zip"
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
             ".gradio", "flagged", "dist"}
SKIP_FILES = {".DS_Store", "demo_video_script.md"}


def project_files() -> list[Path]:
    """The files that go into the ZIP.

    Returns
    -------
    list of Path
        Absolute paths, sorted.
    """
    return [p for p in sorted(ROOT.rglob("*"))
            if p.is_file() and p.name not in SKIP_FILES
            and not SKIP_DIRS.intersection(p.relative_to(ROOT).parts)]


def main() -> None:
    """Write the ZIP and print its size."""
    files = project_files()
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            zf.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    print(f"{OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
