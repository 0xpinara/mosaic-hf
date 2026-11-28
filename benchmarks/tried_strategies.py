"""Optimizations I tried that did not beat the final version.

    python benchmarks/tried_strategies.py        (about 1 minute)

1. Band parallelism: split the grid into horizontal bands and run cell
   colors, matching, placement and color shift for each band on its own
   thread (NumPy and OpenCV release the GIL).
2. Other exact nearest-neighbor searches instead of the k-d tree.

Writes results/lab8/tried_strategies.csv. The output of strategy 1 is
checked to be identical to the package's output.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks import export  # noqa: E402
from benchmarks import harness as H  # noqa: E402
from mosaic_generator import TileManager, config  # noqa: E402
from mosaic_generator.image_processor import assemble_cells, cell_means, crop_to_grid  # noqa: E402
from mosaic_generator.mosaic_builder import shift_toward  # noqa: E402
from mosaic_generator.utils import rgb_to_lab  # noqa: E402

POOLS = {n: ThreadPoolExecutor(max_workers=n) for n in (2, 4)}


def mosaic_in_bands(tiles: TileManager, img: np.ndarray, grid: int, name: str,
                    threads: int) -> np.ndarray:
    """``create_mosaic`` with the grid split into ``threads`` bands of rows.

    Parameters
    ----------
    tiles : TileManager
    img : np.ndarray
    grid : int
    name : str
        Source photo to leave out.
    threads : int

    Returns
    -------
    np.ndarray
        The mosaic, identical to ``MosaicBuilder.create_mosaic``.
    """
    original, cell = crop_to_grid(img, (grid, grid))
    ch = cell[0]
    tileset = tiles.tiles(cell)
    out = np.empty_like(original)
    edges = np.linspace(0, grid, threads + 1).round().astype(int)

    def band(r0: int, r1: int) -> None:
        """All steps for cell rows r0..r1-1, written into ``out``."""
        colors = cell_means(original[r0 * ch:r1 * ch], cell)
        labels = tiles.match(rgb_to_lab(colors).reshape(-1, 3), cell, name).reshape(r1 - r0, grid)
        mosaic = assemble_cells(tileset.images, labels)
        delta = config.COLOR_SHIFT * (colors - tileset.mean_rgb[labels])
        out[r0 * ch:r1 * ch] = shift_toward(mosaic, delta, cell)

    list(POOLS[threads].map(lambda e: band(*e), zip(edges[:-1], edges[1:])))
    return out


def main() -> pd.DataFrame:
    """Time both strategies, save the table and return it.

    Returns
    -------
    pd.DataFrame
        One row per experiment, configuration and method.
    """
    images = H.test_images()
    lab8 = H.Lab8(TileManager())
    rows = []

    impls = {"Lab 1": H.lab1_run, "Lab 8 (create_mosaic)": lab8.mosaic_only}
    for n in POOLS:
        impls[f"Lab 8 in {n} thread bands"] = (
            lambda img, grid, name, n=n: mosaic_in_bands(lab8.tiles, img, grid, name, n))
    runs = H.time_configs(impls, images, H.REQUIRED)
    mean = runs.groupby(["size", "grid", "impl"], sort=False)["seconds"].mean()
    for (size, grid, impl), sec in mean.items():
        same = all(np.array_equal(mosaic_in_bands(lab8.tiles, im, grid, nm, 4),
                                  lab8.mosaic_only(im, grid, nm))
                   for nm, im in images[size].items()) if "bands" in impl else ""
        rows.append({"experiment": "bands", "size": size, "grid": grid, "method": impl,
                     "ms": 1000 * sec, "speedup_vs_lab1": mean[(size, grid, "Lab 1")] / sec,
                     "same_output": same})

    for size, grid in H.REQUIRED[1:]:
        view, cell = crop_to_grid(images[size]["astronaut"], (grid, grid))
        q = rgb_to_lab(cell_means(view, cell)).reshape(-1, 3).astype(np.float32)
        p = np.ascontiguousarray(lab8.tiles.tiles(cell).mean_lab[lab8.tiles.sources != "astronaut"])
        tree = cKDTree(p)
        flann_linear = cv2.flann_Index(p, {"algorithm": 0})
        flann_kdtree = cv2.flann_Index(p, {"algorithm": 1, "trees": 1})
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        methods = {
            "k-d tree (scipy, final)": lambda: tree.query(q, workers=4)[1],
            "matmul (NumPy)": lambda: (q @ (-2 * p.T) + (p * p).sum(1)).argmin(1),
            "cv2.batchDistance, K=1": lambda: cv2.batchDistance(
                q, p, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)[1].ravel(),
            "cv2.BFMatcher": lambda: np.array([m.trainIdx for m in matcher.match(q, p)]),
            "cv2.flann linear": lambda: flann_linear.knnSearch(q, 1)[0].ravel(),
            "cv2.flann k-d tree": lambda: flann_kdtree.knnSearch(q, 1, params={"checks": -1})[0].ravel(),
        }
        ref = tree.query(q)[1]
        for method, fn in methods.items():
            rows.append({"experiment": "matching", "size": size, "grid": grid, "method": method,
                         "ms": 1000 * H.median_seconds(fn, 50), "speedup_vs_lab1": np.nan,
                         "same_output": f"{100 * np.mean(np.asarray(fn()) == ref):.2f}% same tiles"})

    table = pd.DataFrame(rows)
    table.to_csv(H.RESULTS / "tried_strategies.csv", index=False, float_format="%.4g")
    export.write_tried_tables(table)
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    main()
