"""Cut the example photos into the photo tiles in tiles/.

    python scripts/build_tiles.py

Same steps as the Lab 1 code made in memory on every new cell size: every
photo is resized so its short side is 512 px, cropped to whole 64 px
blocks and cut into 64x64 patches (592 tiles from the 7 photos). Each patch
is saved as a lossless PNG named "<photo>__<row>_<col>.png", so the
TileManager knows which photo a tile comes from.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mosaic_generator import config  # noqa: E402
from mosaic_generator.image_processor import split_cells  # noqa: E402
from mosaic_generator.utils import list_image_files  # noqa: E402

SHORT_SIDE = 512


def cut_photo(path: Path, tile: int) -> list[tuple[str, object]]:
    """Cut one photo into tiles.

    Parameters
    ----------
    path : Path
        Photo file.
    tile : int
        Tile side in pixels.

    Returns
    -------
    list of (str, np.ndarray)
        File name and RGB pixels of every tile, in row-major order.
    """
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    s = SHORT_SIDE / min(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)   # as in Lab 1
    rows, cols = img.shape[0] // tile, img.shape[1] // tile
    patches = split_cells(img[:rows * tile, :cols * tile], (tile, tile))
    sep = config.SOURCE_SEPARATOR
    return [(f"{path.stem}{sep}{i // cols:02d}_{i % cols:02d}.png", p)
            for i, p in enumerate(patches)]


def main() -> None:
    """Write all tiles and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--photos", type=Path, default=config.EXAMPLES_DIR)
    parser.add_argument("--out", type=Path, default=config.TILE_DIR)
    parser.add_argument("--tile", type=int, default=config.TILE_SIZE)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.png"):
        old.unlink()
    total = 0
    for path in list_image_files(args.photos, (".jpg", ".jpeg", ".png")):
        tiles = cut_photo(path, args.tile)
        for name, rgb in tiles:
            cv2.imwrite(str(args.out / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_PNG_COMPRESSION, 9])
        total += len(tiles)
        print(f"{path.name:20s} {len(tiles):4d} tiles")
    size = sum(p.stat().st_size for p in args.out.glob("*.png")) / 1e6
    print(f"{total} tiles of {args.tile}x{args.tile} px in {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
