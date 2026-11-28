"""Upload the web app to a public Hugging Face Space.

    hf auth login                                  (once, with a token that can write)
    python scripts/deploy_space.py --dry-run       (list what would be uploaded)
    python scripts/deploy_space.py                 (default Space: piax0x/mosaic-lab8)

Creates the Space if it does not exist (Gradio SDK, ZeroGPU hardware), makes
sure it is public, and uploads only the files the app needs. Free accounts
cannot host Gradio apps on CPU hardware, but they can on ZeroGPU, which starts
an app only if it has a ``@spaces.GPU`` function (``run`` in app.py). README.md
carries the Space settings (SDK version, Python version, app file) in its
front matter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
APP_FILES = [
    "README.md", "app.py", "requirements.txt",
    "mosaic_generator/*.py",           # the package
    "baseline/lab1_mosaic.py",         # for the "Also time the Lab 1 code" checkbox
    "examples/*.jpg",                  # example images shown in the app
    "tiles/*.png",                     # the 592 photo tiles, loaded once at startup
]


def app_files() -> list[Path]:
    """The files that ``APP_FILES`` selects.

    Returns
    -------
    list of Path
        Paths relative to the project root, sorted.
    """
    return sorted({p.relative_to(ROOT) for pattern in APP_FILES for p in ROOT.glob(pattern)
                   if p.is_file()})


def main() -> None:
    """Create the Space if needed, make it public and upload the app files."""
    parser = argparse.ArgumentParser(description="Deploy the mosaic app to Hugging Face Spaces.")
    parser.add_argument("--repo", default="piax0x/mosaic-lab8", help="Space id: user/name")
    parser.add_argument("--dry-run", action="store_true", help="only list the files to upload")
    args = parser.parse_args()

    files = app_files()
    tiles = [f for f in files if f.parts[0] == "tiles"]
    megabytes = sum((ROOT / f).stat().st_size for f in files) / 1e6
    print(f"{len(files)} files ({len(tiles)} tiles), {megabytes:.1f} MB")
    if args.dry_run:
        print("\n".join(str(f) for f in files if f not in tiles))
        return

    api = HfApi()
    api.create_repo(args.repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g",
                    private=False, exist_ok=True)
    api.update_repo_settings(args.repo, repo_type="space", private=False)   # open without login
    api.upload_folder(folder_path=ROOT, repo_id=args.repo, repo_type="space",
                      allow_patterns=APP_FILES,
                      commit_message="Lab 8: profiled, optimized and modular mosaic generator")
    print(f"done: https://huggingface.co/spaces/{args.repo} (the build takes a few minutes)")


if __name__ == "__main__":
    main()
