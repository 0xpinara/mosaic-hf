"""Benchmark code shared by profiling_analysis.ipynb and run_benchmarks.py.

Two Lab 1 versions are compared with Lab 8, both from baseline/lab1_mosaic.py
and both unchanged, in Photo tiles mode (the Lab 8 task: match cells to tile
images):

- Baseline: ``mosaic_loops``, the loop version I wrote for the Lab 1 speed
  comparison (allowed as the Lab 8 baseline by the course staff). It loops
  over the cells; Lab 8 is timed on exactly the same work.
- Second comparison: ``make_mosaic``, the vectorized code the Lab 1 app ran.

Lab 1 always worked at 1024 px, so its SIZE constant is set to the test
image size here. Then all versions cut the same cells: a 32x32 grid on a
512x512 image gives 16x16 px cells, as the Lab 8 handout defines it.
"""

from __future__ import annotations

import gc
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "baseline"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import lab1_mosaic as lab1  # noqa: E402
from mosaic_generator import MosaicBuilder, MosaicResult, TileManager, config, metrics  # noqa: E402
from mosaic_generator.image_processor import (assemble_cells, cell_means, center_square,  # noqa: E402
                                              crop_to_grid, load_image, resize)
from mosaic_generator.mosaic_builder import segmented_view, shift_toward  # noqa: E402
from mosaic_generator.utils import MATCHERS, make_matcher, rgb_to_lab  # noqa: E402

SIZES = (256, 512, 1024)
GRIDS = (16, 32, 64)
CONFIGS = [(size, grid) for size in SIZES for grid in GRIDS]     # all 9 combinations
REQUIRED = [(256, 16), (512, 32), (1024, 64)]
REPEATS = 5              # timed runs per image and configuration (the lab asks for >= 3)
RESULTS = ROOT / "results" / "lab8"
PHOTO = config.PHOTO_TILES

Impl = Callable[[np.ndarray, int, str], object]


# --- environment and test images -------------------------------------------

def environment() -> dict[str, object]:
    """Versions and hardware, printed with every result.

    Returns
    -------
    dict
    """
    cpu = platform.processor() or platform.machine()
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True, check=True).stdout.strip() or cpu
    except (OSError, subprocess.CalledProcessError):
        pass
    import skimage
    return {"python": platform.python_version(), "numpy": np.__version__,
            "opencv": cv2.__version__, "scipy": scipy.__version__,
            "scikit-image": skimage.__version__, "pandas": pd.__version__,
            "os": f"{platform.system()} {platform.release()}", "cpu": cpu,
            "cores": os.cpu_count(), "opencv_threads": cv2.getNumThreads()}


def test_images(sizes: tuple[int, ...] = SIZES) -> dict[int, dict[str, np.ndarray]]:
    """The 7 example photos, center-cropped to squares and resized to each size.

    Parameters
    ----------
    sizes : tuple of int
        Side lengths in pixels.

    Returns
    -------
    dict
        ``images[size][name]`` is a uint8 array of shape (size, size, 3).
    """
    photos = {p.stem: center_square(load_image(p))
              for p in sorted(config.EXAMPLES_DIR.glob("*.jpg"))}
    return {s: {name: np.ascontiguousarray(resize(img, s, s)) for name, img in photos.items()}
            for s in sizes}


# --- the two implementations, called the same way --------------------------

def lab1_run(img: np.ndarray, grid: int, name: str,
             style: str = PHOTO) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lab 1 ``make_mosaic`` at the image's own size.

    Parameters
    ----------
    img : np.ndarray
        Square test image.
    grid : int
        Cells per side.
    name : str
        Example photo the image comes from; its tiles are left out.
    style : str
        Tile style.

    Returns
    -------
    tuple of np.ndarray
        Original (resized and cropped), segmented view and mosaic.
    """
    lab1.SIZE = img.shape[0]
    return lab1.make_mosaic(img, grid, style, config.DEFAULT_COLORS, exclude=f"{name}.jpg")


def lab1_labels(img: np.ndarray, grid: int, name: str) -> np.ndarray:
    """Tile index of every cell in the Lab 1 code (for the correctness check).

    Parameters
    ----------
    img : np.ndarray
    grid : int
    name : str

    Returns
    -------
    np.ndarray
        int, shape (grid, grid), indices into the full tile set.
    """
    lab1.SIZE = img.shape[0]
    im, cell = lab1.preprocess(img, grid)
    colors = lab1.cell_colors(im, cell)
    _, pal, source = lab1.photo_tiles(cell)
    keep = source != f"{name}.jpg"
    return np.flatnonzero(keep)[lab1.classify(colors, pal[keep])]


class Lab1Loops:
    """The baseline: Lab 1's nested-loop version of the grid steps (``mosaic_loops``).

    For every cell it computes the mean color, converts it to CIELAB, finds
    the closest tile and copies it, one cell after the other. As in Lab 1's
    own speed test, the image is preprocessed and the tile set is prepared
    outside the timed call (once per image and grid size). The color shift
    is not part of this version, so Lab 8 is compared without it.
    """

    def __init__(self) -> None:
        """Start with an empty cache of prepared inputs."""
        self._prepared: dict[tuple[int, int, str], tuple] = {}

    def prepare(self, img: np.ndarray, grid: int, name: str) -> tuple:
        """Preprocessed image, cell size, tile colors and tiles for one image.

        Parameters
        ----------
        img : np.ndarray
        grid : int
        name : str
            Source photo whose tiles are left out.

        Returns
        -------
        tuple
            ``(image, cell, tile_colors, tiles)``: the arguments of ``mosaic_loops``.
        """
        key = (id(img), grid, name)
        if key not in self._prepared:
            lab1.SIZE = img.shape[0]
            image, cell = lab1.preprocess(img, grid)
            tiles, colors, source = lab1.photo_tiles(cell)
            keep = source != f"{name}.jpg"
            self._prepared[key] = (image, cell, colors[keep], tiles[keep])
        return self._prepared[key]

    def __call__(self, img: np.ndarray, grid: int, name: str) -> np.ndarray:
        """Run ``mosaic_loops`` on the prepared inputs.

        Parameters
        ----------
        img : np.ndarray
        grid : int
        name : str

        Returns
        -------
        np.ndarray
            The mosaic (no color shift).
        """
        return lab1.mosaic_loops(*self.prepare(img, grid, name))


class Lab8:
    """The optimized package, called like ``lab1_run``.

    Parameters
    ----------
    tile_manager : TileManager, optional
        Loaded once and shared; a new one is made if not given.
    """

    def __init__(self, tile_manager: TileManager | None = None) -> None:
        """Keep one builder per (grid, style), as an app would."""
        self.tiles = tile_manager or TileManager()
        self._builders: dict[tuple[int, str], MosaicBuilder] = {}

    def builder(self, grid: int, style: str = PHOTO) -> MosaicBuilder:
        """The cached builder for a grid size and style.

        Parameters
        ----------
        grid : int
        style : str

        Returns
        -------
        MosaicBuilder
        """
        key = (grid, style)
        if key not in self._builders:
            self._builders[key] = MosaicBuilder(self.tiles, grid_size=grid, style=style)
        return self._builders[key]

    def __call__(self, img: np.ndarray, grid: int, name: str, style: str = PHOTO) -> MosaicResult:
        """Mosaic plus segmented view: the same outputs as Lab 1 ``make_mosaic``.

        Parameters
        ----------
        img : np.ndarray
        grid : int
        name : str
            Source photo to leave out.
        style : str

        Returns
        -------
        MosaicResult
        """
        result = self.builder(grid, style).build(img, exclude=name)
        _ = result.segmented          # Lab 1 always made this view, so it is timed here too
        return result

    def mosaic_only(self, img: np.ndarray, grid: int, name: str) -> np.ndarray:
        """Only the mosaic (``create_mosaic``); the segmented view is not made.

        Parameters
        ----------
        img : np.ndarray
        grid : int
        name : str

        Returns
        -------
        np.ndarray
        """
        return self.builder(grid).create_mosaic(img, exclude=name)

    def same_steps(self, img: np.ndarray, grid: int, name: str) -> np.ndarray:
        """The same work as ``Lab1Loops``: ``create_mosaic`` with no color shift.

        Parameters
        ----------
        img : np.ndarray
        grid : int
        name : str

        Returns
        -------
        np.ndarray
            Bit-identical to the ``Lab1Loops`` mosaic.
        """
        key = (grid, "same steps")
        if key not in self._builders:
            self._builders[key] = MosaicBuilder(self.tiles, grid_size=grid, color_shift=0)
        return self._builders[key].create_mosaic(img, exclude=name)


# --- timing ----------------------------------------------------------------

@contextmanager
def no_gc() -> Iterator[None]:
    """Turn off the garbage collector while timing (as ``timeit`` does)."""
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def median_seconds(fn: Callable[[], object], repeats: int = 7) -> float:
    """Median wall time of ``fn()`` after one warm-up call.

    Parameters
    ----------
    fn : callable
    repeats : int

    Returns
    -------
    float
    """
    fn()
    times = []
    with no_gc():
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    return float(np.median(times))


def time_configs(impls: dict[str, Impl], images: dict[int, dict[str, np.ndarray]],
                 configs: list[tuple[int, int]] = CONFIGS, repeats: int = REPEATS) -> pd.DataFrame:
    """Time every implementation on every image and configuration.

    For every image, each implementation makes one warm-up call (this fills
    its caches; cold starts are timed by ``time_cold``) and then ``repeats``
    timed calls, back to back. The implementations take turns image by
    image, so all see the same machine state over the run. Strict
    call-by-call alternation would be unfair to the faster version: the
    Lab 1 code leaves about 20 MB of freed temporaries behind, which slows
    the next call down by up to 20%.

    Parameters
    ----------
    impls : dict of str to callable
        Name to ``fn(img, grid, name)``.
    images : dict
        From ``test_images``.
    configs : list of (size, grid)
    repeats : int

    Returns
    -------
    pd.DataFrame
        One row per timed call: impl, size, grid, image, run, seconds.
    """
    rows = []
    with no_gc():
        for size, grid in configs:
            for name, img in images[size].items():
                for impl, fn in impls.items():
                    fn(img, grid, name)                       # warm-up
                    for run in range(repeats):
                        t0 = time.perf_counter()
                        fn(img, grid, name)
                        rows.append((impl, size, grid, name, run, time.perf_counter() - t0))
    return pd.DataFrame(rows, columns=["impl", "size", "grid", "image", "run", "seconds"])


def summarize(runs: pd.DataFrame, baseline: str = "Lab 1", new: str = "Lab 8") -> pd.DataFrame:
    """Mean and standard deviation per configuration, and the speedup.

    Parameters
    ----------
    runs : pd.DataFrame
        From ``time_configs``.
    baseline, new : str
        Implementation names to compare.

    Returns
    -------
    pd.DataFrame
        size, grid, baseline_s, baseline_std, lab8_s, lab8_std, speedup.
    """
    stats = runs.groupby(["size", "grid", "impl"])["seconds"].agg(["mean", "std"]).unstack("impl")
    table = pd.DataFrame({"baseline_s": stats["mean"][baseline], "baseline_std": stats["std"][baseline],
                          "lab8_s": stats["mean"][new], "lab8_std": stats["std"][new]})
    table["speedup"] = table["baseline_s"] / table["lab8_s"]
    return table.reset_index()


def timing_table(summary: pd.DataFrame, configs: list[tuple[int, int]] = REQUIRED) -> pd.DataFrame:
    """The handout's timing template for some configurations.

    Parameters
    ----------
    summary : pd.DataFrame
        From ``summarize``.
    configs : list of (size, grid)

    Returns
    -------
    pd.DataFrame
        Formatted strings, ready to show.
    """
    t = summary.set_index(["size", "grid"]).loc[configs].reset_index()
    return pd.DataFrame({
        "Image size": [f"{s}×{s}" for s in t["size"]],
        "Grid size": [f"{g}×{g}" for g in t["grid"]],
        "Baseline time (s)": [f"{v:.4g}" for v in t["baseline_s"]],
        "Lab 8 time (s)": [f"{v:.4g}" for v in t["lab8_s"]],
        "Speedup": [f"{v:.1f}×" for v in t["speedup"]],
    })


def time_cold(images: dict[int, dict[str, np.ndarray]], lab8: Lab8,
              configs: list[tuple[int, int]] = CONFIGS, repeats: int = 3,
              name: str = "astronaut") -> pd.DataFrame:
    """First request at a new cell size, with empty caches.

    Lab 1 then re-reads and cuts the 7 photos (its ``lru_cache`` is empty).
    Lab 8 only resizes the tiles it loaded at startup and builds a k-d tree.

    Parameters
    ----------
    images : dict
    lab8 : Lab8
    configs : list of (size, grid)
    repeats : int
    name : str
        Test image.

    Returns
    -------
    pd.DataFrame
        size, grid, lab1_cold_s, lab8_cold_s, speedup (means over the repeats).
    """
    rows = []
    for size, grid in configs:
        img = images[size][name]
        for _ in range(repeats):
            lab1.photo_tiles.cache_clear()
            t0 = time.perf_counter()
            lab1_run(img, grid, name)
            t1 = time.perf_counter()
            lab8.tiles.clear_cache()
            t2 = time.perf_counter()
            lab8(img, grid, name)
            rows.append((size, grid, t1 - t0, time.perf_counter() - t2))
    df = pd.DataFrame(rows, columns=["size", "grid", "lab1_cold_s", "lab8_cold_s"])
    df = df.groupby(["size", "grid"]).mean().reset_index()
    df["speedup"] = df["lab1_cold_s"] / df["lab8_cold_s"]
    return df


def request_impls(lab8: Lab8) -> dict[str, Impl]:
    """Mosaic plus MSE and SSIM, as each web app does on every request.

    Parameters
    ----------
    lab8 : Lab8

    Returns
    -------
    dict of str to callable
    """
    def lab1_request(img: np.ndarray, grid: int, name: str) -> tuple[float, float]:
        original, _, mosaic = lab1_run(img, grid, name)
        return lab1.mse(original, mosaic), lab1.ssim(original, mosaic)

    def lab8_request(img: np.ndarray, grid: int, name: str) -> dict[str, float]:
        result = lab8(img, grid, name)
        return metrics.similarity(result.original, result.mosaic)

    return {"Lab 1": lab1_request, "Lab 8": lab8_request}


# --- one optimization at a time --------------------------------------------

LOOP_STAGES = (
    "Lab 1 loops (baseline)",
    "1. no cell loop: Lab 1 vectorized",
    "2. k-d tree, cached tile colors",
    "3. integral image = Lab 8",
)


class LoopStages:
    """From the loop baseline to Lab 8, one optimization at a time.

    All levels do the work of ``Lab1Loops`` (no color shift) and give
    bit-identical mosaics. Level 1 is Lab 1's vectorized version of the same
    steps (``mosaic_vectorized``); level 3 is the Lab 8 package.

    Parameters
    ----------
    loops : Lab1Loops
    lab8 : Lab8
    """

    def __init__(self, loops: Lab1Loops, lab8: Lab8) -> None:
        """Keep the two versions to compare."""
        self.loops, self.lab8 = loops, lab8

    def run(self, level: int, img: np.ndarray, grid: int, name: str) -> np.ndarray:
        """The mosaic at one optimization level.

        Parameters
        ----------
        level : int
            0..3.
        img : np.ndarray
        grid : int
        name : str

        Returns
        -------
        np.ndarray
        """
        if level == 3:
            return self.lab8.same_steps(img, grid, name)
        image, c, colors, tiles = self.loops.prepare(img, grid, name)
        if level == 0:
            return lab1.mosaic_loops(image, c, colors, tiles)
        if level == 1:
            return lab1.mosaic_vectorized(image, c, colors, tiles)
        cell, tm = (c, c), self.lab8.tiles
        cell_lab = rgb_to_lab(lab1.cell_colors(image, c)).reshape(-1, 3)
        labels = tm.match(cell_lab, cell, exclude=name).reshape(grid, grid)
        return assemble_cells(tm.tiles(cell).images, labels)

    def impls(self) -> dict[str, Impl]:
        """One ``fn(img, grid, name)`` per level, named after ``LOOP_STAGES``.

        Returns
        -------
        dict of str to callable
        """
        return {LOOP_STAGES[k]: (lambda img, grid, name, k=k: self.run(k, img, grid, name))
                for k in range(len(LOOP_STAGES))}

    def check(self, images: dict[int, dict[str, np.ndarray]],
              configs: list[tuple[int, int]] = REQUIRED) -> pd.DataFrame:
        """Compare every level's mosaic with the level before it.

        Parameters
        ----------
        images : dict
        configs : list of (size, grid)

        Returns
        -------
        pd.DataFrame
            stage, number of mosaics compared, all bit-identical.
        """
        rows = []
        for k in range(1, len(LOOP_STAGES)):
            same = [np.array_equal(self.run(k - 1, img, grid, name), self.run(k, img, grid, name))
                    for size, grid in configs for name, img in images[size].items()]
            rows.append((LOOP_STAGES[k], len(same), all(same)))
        return pd.DataFrame(rows, columns=["stage", "mosaics compared", "bit-identical"])


STAGES = (
    "Lab 1 vectorized",
    "1. tiles + features cached",
    "2. k-d tree matching",
    "3. integral-image cell means",
    "4. uint8 color shift",
    "5. fast segmented view = Lab 8",
)


class Stages:
    """The Lab 1 pipeline with the optimizations switched on one at a time.

    Level 0 is the Lab 1 code itself. Level k has optimizations 1..k; the
    other steps run the Lab 1 lines. Level 5 equals ``MosaicBuilder.build``
    plus the segmented view.

    Parameters
    ----------
    tiles : TileManager
        k-d tree tile manager (levels 2-5). Level 1 gets its own manager with
        the Lab 1 broadcast matcher.
    """

    def __init__(self, tiles: TileManager) -> None:
        """Make the extra tile manager for level 1."""
        self.kdtree = tiles
        self.broadcast = TileManager(tiles.tile_directory, matcher="broadcast")

    def run(self, level: int, img: np.ndarray, grid: int,
            name: str) -> tuple[np.ndarray, np.ndarray]:
        """Segmented view and mosaic at one optimization level.

        Parameters
        ----------
        level : int
            0..5.
        img : np.ndarray
        grid : int
        name : str

        Returns
        -------
        tuple of np.ndarray
            (segmented, mosaic).
        """
        if level == 0:
            _, seg, mosaic = lab1_run(img, grid, name)
            return seg, mosaic
        view, cell = crop_to_grid(img, (grid, grid))
        c = cell[0]
        colors = cell_means(view, cell) if level >= 3 else lab1.cell_colors(view, c)
        tm = self.kdtree if level >= 2 else self.broadcast
        tiles = tm.tiles(cell)
        labels = tm.match(rgb_to_lab(colors).reshape(-1, 3), cell, exclude=name).reshape(grid, grid)
        mosaic = assemble_cells(tiles.images, labels)
        delta = config.COLOR_SHIFT * (colors - tiles.mean_rgb[labels])
        if level >= 4:
            mosaic = shift_toward(mosaic, delta, cell)
        else:                                   # the Lab 1 lines
            m = mosaic.astype(np.float32)
            m += delta.repeat(c, axis=0).repeat(c, axis=1)
            mosaic = np.clip(m, 0, 255).round().astype(np.uint8)
        if level >= 5:
            seg = segmented_view(tiles.mean_rgb[labels], cell)
        else:                                   # the Lab 1 lines
            seg = np.clip(tiles.mean_rgb[labels], 0, 255).round().astype(np.uint8)
            seg = seg.repeat(c, axis=0).repeat(c, axis=1)
            seg[::c] = seg[:, ::c] = config.GRID_LINE_VALUE
            seg[-1] = seg[:, -1] = config.GRID_LINE_VALUE
        return seg, mosaic

    def impls(self) -> dict[str, Impl]:
        """One ``fn(img, grid, name)`` per level, named after ``STAGES``.

        Returns
        -------
        dict of str to callable
        """
        return {STAGES[k]: (lambda img, grid, name, k=k: self.run(k, img, grid, name))
                for k in range(len(STAGES))}


def stage_table(runs: pd.DataFrame, stages: tuple[str, ...] = STAGES) -> pd.DataFrame:
    """Mean time per level and configuration, with step and total speedups.

    Parameters
    ----------
    runs : pd.DataFrame
        From ``time_configs(Stages(...).impls(), ...)``.
    stages : tuple of str
        Level names in order (``STAGES`` or ``LOOP_STAGES``).

    Returns
    -------
    pd.DataFrame
        size, grid, stage, ms, step_speedup, total_speedup.
    """
    mean = runs.groupby(["size", "grid", "impl"], sort=False)["seconds"].mean().reset_index()
    mean["level"] = mean["impl"].map({s: k for k, s in enumerate(stages)})
    mean = mean.sort_values(["size", "grid", "level"])
    mean["ms"] = 1000 * mean["seconds"]
    by_config = mean.groupby(["size", "grid"])["seconds"]
    mean["step_speedup"] = by_config.shift(1) / mean["seconds"]
    mean["total_speedup"] = by_config.transform("first") / mean["seconds"]
    return mean.rename(columns={"impl": "stage"})[
        ["size", "grid", "stage", "ms", "step_speedup", "total_speedup"]].reset_index(drop=True)


def check_stages(stages: Stages, images: dict[int, dict[str, np.ndarray]],
                 configs: list[tuple[int, int]] = REQUIRED) -> pd.DataFrame:
    """Compare every level's output with the level before it.

    Parameters
    ----------
    stages : Stages
    images : dict
    configs : list of (size, grid)

    Returns
    -------
    pd.DataFrame
        stage, same segmented view (all images), largest pixel difference.
    """
    rows = []
    for k in range(1, len(STAGES)):
        same_seg, max_diff = True, 0
        for size, grid in configs:
            for name, img in images[size].items():
                seg0, m0 = stages.run(k - 1, img, grid, name)
                seg1, m1 = stages.run(k, img, grid, name)
                same_seg &= bool(np.array_equal(seg0, seg1))
                max_diff = max(max_diff, int(np.abs(m0.astype(np.int16) - m1).max()))
        rows.append((STAGES[k], same_seg, max_diff))
    return pd.DataFrame(rows, columns=["stage", "same tiles in every cell", "max pixel change"])


# --- strategies, metrics and correctness -----------------------------------

def time_matchers(lab8: Lab8, image: np.ndarray, grids: tuple[int, ...] = (16, 32, 64, 128),
                  tile_counts: tuple[int, ...] = (64, 592, 2048, 8192), n_query: int = 4096,
                  max_tensor_mb: float = 300.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Query time of the three nearest-color strategies.

    (a) Number of cells grows (16x16 to 128x128 grid on a 1024 px image),
        the 592 real tiles. (b) Number of tiles grows (random colors),
        4096 cells. The broadcast method is skipped when its temporary
        array would exceed ``max_tensor_mb``.

    Parameters
    ----------
    lab8 : Lab8
    image : np.ndarray
        1024x1024 test image.
    grids, tile_counts : tuple of int
    n_query : int
    max_tensor_mb : float

    Returns
    -------
    by_cells, by_tiles : pd.DataFrame
        method, cells or tiles, query_ms.
    """
    def run(points: np.ndarray, queries: np.ndarray) -> dict[str, float]:
        out = {}
        for method in MATCHERS:
            if method == "broadcast" and len(points) * len(queries) * 12 / 1e6 > max_tensor_mb:
                out[method] = np.nan
                continue
            matcher = make_matcher(points, method)
            out[method] = 1000 * median_seconds(lambda: matcher.query(queries), 5)
        return out

    rows_a = []
    for g in grids:
        view, cell = crop_to_grid(image, (g, g))
        queries = rgb_to_lab(cell_means(view, cell)).reshape(-1, 3)
        points = lab8.tiles.tiles(cell).mean_lab
        rows_a += [(m, g * g, t) for m, t in run(points, queries).items()]
    rng = np.random.default_rng(0)
    view, cell = crop_to_grid(image, (64, 64))
    queries = rgb_to_lab(cell_means(view, cell)).reshape(-1, 3)[:n_query]
    rows_b = []
    for p in tile_counts:
        points = rgb_to_lab(rng.uniform(0, 255, (p, 3)))
        rows_b += [(m, p, t) for m, t in run(points, queries).items()]
    return (pd.DataFrame(rows_a, columns=["method", "cells", "query_ms"]),
            pd.DataFrame(rows_b, columns=["method", "tiles", "query_ms"]))


def time_metrics(images: dict[int, dict[str, np.ndarray]], lab8: Lab8, grid: int = 32,
                 name: str = "astronaut") -> pd.DataFrame:
    """SSIM and MSE: scikit-image / Lab 1 versions against the Lab 8 versions.

    Parameters
    ----------
    images : dict
    lab8 : Lab8
    grid : int
    name : str

    Returns
    -------
    pd.DataFrame
        One row per image size with times (ms) and value differences.
    """
    rows = []
    for size in sorted(images):
        r = lab8(images[size][name], grid, name)
        a, b = r.original, r.mosaic
        rows.append({
            "size": size,
            "ssim_skimage_ms": 1000 * median_seconds(lambda: metrics.ssim_reference(a, b), 5),
            "ssim_lab8_ms": 1000 * median_seconds(lambda: metrics.ssim(a, b)),
            "ssim_abs_diff": abs(metrics.ssim(a, b) - metrics.ssim_reference(a, b)),
            "mse_lab1_ms": 1000 * median_seconds(lambda: lab1.mse(a, b)),
            "mse_lab8_ms": 1000 * median_seconds(lambda: metrics.mse(a, b)),
            "mse_abs_diff": abs(metrics.mse(a, b) - lab1.mse(a, b)),
        })
    df = pd.DataFrame(rows)
    df["ssim_speedup"] = df["ssim_skimage_ms"] / df["ssim_lab8_ms"]
    df["mse_speedup"] = df["mse_lab1_ms"] / df["mse_lab8_ms"]
    return df


def correctness(images: dict[int, dict[str, np.ndarray]], lab8: Lab8,
                configs: list[tuple[int, int]] = CONFIGS) -> pd.DataFrame:
    """Compare the Lab 8 output with the Lab 1 output, image by image.

    Parameters
    ----------
    images : dict
    lab8 : Lab8
    configs : list of (size, grid)

    Returns
    -------
    pd.DataFrame
        size, grid, image, same_tile (fraction of cells), mse, max_diff,
        same_pixels (fraction), same_segmented.
    """
    rows = []
    for size, grid in configs:
        for name, img in images[size].items():
            _, seg1, mosaic1 = lab1_run(img, grid, name)
            r = lab8(img, grid, name)
            rows.append({
                "size": size, "grid": grid, "image": name,
                "same_tile": float(np.mean(lab1_labels(img, grid, name) == r.labels)),
                "mse": metrics.mse(mosaic1, r.mosaic),
                "max_diff": int(np.abs(mosaic1.astype(np.int16) - r.mosaic).max()),
                "same_pixels": float(np.mean(mosaic1 == r.mosaic)),
                "same_segmented": bool(np.array_equal(seg1, r.segmented)),
            })
    return pd.DataFrame(rows)


def styles_exact(images: dict[int, dict[str, np.ndarray]], lab8: Lab8,
                 configs: list[tuple[int, int]] = REQUIRED) -> pd.DataFrame:
    """The four drawn styles: is every Lab 8 mosaic bit-identical to Lab 1's?

    Parameters
    ----------
    images : dict
    lab8 : Lab8
    configs : list of (size, grid)

    Returns
    -------
    pd.DataFrame
        style, mosaics compared, identical.
    """
    rows = []
    for style in config.STYLES:
        if style == PHOTO:
            continue
        same = [np.array_equal(lab1_run(img, grid, name, style)[2],
                               lab8(img, grid, name, style).mosaic)
                for size, grid in configs for name, img in images[size].items()]
        rows.append((style, len(same), all(same)))
    return pd.DataFrame(rows, columns=["style", "mosaics compared", "bit-identical"])


def correctness_loops(images: dict[int, dict[str, np.ndarray]], loops: Lab1Loops, lab8: Lab8,
                      configs: list[tuple[int, int]] = CONFIGS) -> pd.DataFrame:
    """Compare the Lab 8 mosaic with the loop baseline, image by image.

    Parameters
    ----------
    images : dict
    loops : Lab1Loops
    lab8 : Lab8
    configs : list of (size, grid)

    Returns
    -------
    pd.DataFrame
        size, grid, image, identical (bit for bit), mse, max_diff.
    """
    rows = []
    for size, grid in configs:
        for name, img in images[size].items():
            a, b = loops(img, grid, name), lab8.same_steps(img, grid, name)
            rows.append({"size": size, "grid": grid, "image": name,
                         "identical": bool(np.array_equal(a, b)), "mse": metrics.mse(a, b),
                         "max_diff": int(np.abs(a.astype(np.int16) - b).max())})
    return pd.DataFrame(rows)


# --- figures ---------------------------------------------------------------
# Categorical slots in fixed order (validated with the dataviz palette checker):
# slot 1 blue = Lab 1 loops (baseline), slot 2 orange = Lab 8, slot 3 aqua = Lab 1
# vectorized. The same version has the same color in every figure.
LOOPS_COLOR, LAB8_COLOR, VEC_COLOR = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#9a9a9a"
INK, INK_SOFT, RULE = "#191919", "#666666", "#e3e3e3"
LABEL_BOX = {"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none"}


def _setup() -> None:
    """Quiet, report-sized matplotlib style."""
    matplotlib.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK_SOFT,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": RULE, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220,
        "savefig.bbox": "tight", "figure.dpi": 110,
    })


def _ms_axis(ax: matplotlib.axes.Axes) -> None:
    """Log y axis with plain millisecond labels."""
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _config_labels(summary: pd.DataFrame) -> list[str]:
    """Tick labels such as '512 px\\n32×32', with the 3 required ones marked."""
    return [f"{s} px\n{g}×{g}{' *' if (s, g) in REQUIRED else ''}"
            for s, g in zip(summary["size"], summary["grid"])]


def plot_time_speedup(summary: pd.DataFrame, path: Path | None = None,
                      baseline: str = "Lab 1 loops (baseline)", color: str = LOOPS_COLOR,
                      target: float | None = 20.0) -> matplotlib.figure.Figure:
    """Report figure: time per mosaic (top, log) and speedup (bottom), one x axis.

    Parameters
    ----------
    summary : pd.DataFrame
        From ``summarize``.
    path : Path, optional
    baseline : str
        Legend name of the version Lab 8 is compared with.
    color : str
        Its color.
    target : float or None
        Speedup target drawn as a dashed line (None: no line).

    Returns
    -------
    matplotlib.figure.Figure
    """
    _setup()
    import matplotlib.pyplot as plt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 3.05), sharex=True,
                                      gridspec_kw={"height_ratios": [1.15, 1]})
    x = np.arange(len(summary))
    width = 0.36
    top.bar(x - width / 2 - 0.02, 1000 * summary["baseline_s"], width, color=color,
            label=baseline)
    top.bar(x + width / 2 + 0.02, 1000 * summary["lab8_s"], width, color=LAB8_COLOR,
            label="Lab 8 package")
    _ms_axis(top)
    top.set_ylabel("time per\nmosaic (ms, log)")
    top.set_ylim(top=top.get_ylim()[1] * 3)
    top.legend(loc="upper left", ncols=2)
    bars = bottom.bar(x, summary["speedup"], 0.6, color=LAB8_COLOR)
    bottom.bar_label(bars, [f"{v:.1f}×" for v in summary["speedup"]], padding=2,
                     fontsize=7.5, color=INK, bbox=LABEL_BOX)
    if target:                  # label at the right end of the line, clear of the bars
        bottom.axhline(target, color=INK_SOFT, lw=1, ls=(0, (4, 3)))
        bottom.text(len(summary) - 0.45, target, f"{target:g}×\ntarget", va="center",
                    ha="left", color=INK_SOFT, fontsize=7.5, linespacing=0.95)
        bottom.set_xlim(-0.6, len(summary) + 0.35)
    bottom.set_ylabel("speedup\n(Lab 1 / Lab 8)")
    bottom.set_ylim(0, max(summary["speedup"].max(), target or 0) * 1.22)
    bottom.set_xticks(x, _config_labels(summary))
    _save(fig, path)
    return fig


def plot_scaling(summary: pd.DataFrame, path: Path | None = None,
                 baseline: str = "Lab 1 loops", color: str = LOOPS_COLOR) -> matplotlib.figure.Figure:
    """Small multiples: time against grid size, one panel per image size.

    Parameters
    ----------
    summary : pd.DataFrame
    path : Path, optional
    baseline : str
        Name of the version Lab 8 is compared with.
    color : str
        Its color.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(SIZES), figsize=(7.0, 1.8), sharey=True)
    for i, (ax, size) in enumerate(zip(axes, SIZES)):
        d = summary[summary["size"] == size]
        for column, line_color, label in (("baseline_s", color, baseline),
                                          ("lab8_s", LAB8_COLOR, "Lab 8")):
            ax.plot(d["grid"], 1000 * d[column], "-o", color=line_color, lw=2, ms=4.5,
                    label=label, markeredgecolor="white", markeredgewidth=0.8)
            if i == len(SIZES) - 1:     # direct labels on the last panel
                ax.annotate(label, (d["grid"].iloc[-1], 1000 * d[column].iloc[-1]),
                            xytext=(6, 0), textcoords="offset points", va="center",
                            color=INK, fontsize=7.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(GRIDS), [f"{g}×{g}" for g in GRIDS])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(GRIDS[0] / 1.35, GRIDS[-1] * 2.1)
        ax.set_title(f"{size}×{size} px image")
        ax.set_xlabel("grid size")
        ax.grid(True, axis="both")
    _ms_axis(axes[0])
    axes[0].set_ylabel("time per mosaic (ms, log)")
    axes[0].legend(loc="upper left")
    _save(fig, path)
    return fig


def plot_stages(table: pd.DataFrame, size: int = 512, grid: int = 32,
                path: Path | None = None, color: str = LOOPS_COLOR) -> matplotlib.figure.Figure:
    """Horizontal bars: time after each optimization for one configuration.

    Parameters
    ----------
    table : pd.DataFrame
        From ``stage_table``.
    size, grid : int
    path : Path, optional
    color : str
        Color of the first bar (the version the ladder starts from).

    Returns
    -------
    matplotlib.figure.Figure
    """
    _setup()
    d = table[(table["size"] == size) & (table["grid"] == grid)].reset_index(drop=True)
    fig, ax = plt_subplots((7.0, 0.42 * len(d) + 0.55))
    colors = [color] + ["#b8b8b8"] * (len(d) - 2) + [LAB8_COLOR]
    y = np.arange(len(d))[::-1]
    bars = ax.barh(y, d["ms"], 0.62, color=colors)
    ax.bar_label(bars, [f"{ms:.2f} ms" + ("" if k == 0 else f"  ({t:.1f}× total)")
                        for k, (ms, t) in enumerate(zip(d["ms"], d["total_speedup"]))],
                 padding=3, fontsize=7.5, color=INK)
    ax.set_yticks(y, d["stage"])
    ax.set_xlabel(f"time per mosaic (ms), {size}×{size} px image, {grid}×{grid} grid")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlim(0, d["ms"].max() * 1.32)
    _save(fig, path)
    return fig


def plot_matchers(by_cells: pd.DataFrame, by_tiles: pd.DataFrame,
                  path: Path | None = None) -> matplotlib.figure.Figure:
    """Two panels: query time against the number of cells and of tiles.

    Parameters
    ----------
    by_cells, by_tiles : pd.DataFrame
        From ``time_matchers``.
    path : Path, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    _setup()
    import matplotlib.pyplot as plt
    styles = {"broadcast": (VEC_COLOR, "broadcast (Lab 1 vectorized)"),
              "matmul": (NEUTRAL, "matmul"), "kdtree": (LAB8_COLOR, "k-d tree (Lab 8)")}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, (df, column, label) in zip(axes, ((by_cells, "cells", "cells (592 tiles)"),
                                              (by_tiles, "tiles", "tiles (4096 cells)"))):
        for method, (color, name) in styles.items():
            d = df[df["method"] == method].dropna()
            ax.plot(d[column], d["query_ms"], "-o", color=color, lw=2, ms=4.5, label=name,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_xticks(df[column].unique(), [f"{v:,}" for v in df[column].unique()])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(f"number of {label}")
        ax.grid(True, axis="both")
    _ms_axis(axes[0])
    axes[0].set_ylabel("matching time (ms, log)")
    axes[0].legend(loc="upper left")
    _save(fig, path)
    return fig


def plot_examples(images: dict[int, dict[str, np.ndarray]], lab8: Lab8, size: int = 512,
                  grid: int = 32, names: tuple[str, ...] = ("astronaut", "halo"),
                  path: Path | None = None) -> matplotlib.figure.Figure:
    """Input, Lab 1 vectorized and Lab 8 mosaics (with the color shift), and their difference (x50).

    Parameters
    ----------
    images : dict
    lab8 : Lab8
    size, grid : int
    names : tuple of str
    path : Path, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    _setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(names), 4, figsize=(7.0, 2.05 * len(names)), layout="constrained")
    for row, name in zip(np.atleast_2d(axes), names):
        img = images[size][name]
        m1 = lab1_run(img, grid, name)[2]
        m8 = lab8(img, grid, name).mosaic
        diff = np.abs(m1.astype(np.int16) - m8).max(axis=2)
        panels = [(img, "input"), (m1, "Lab 1 vectorized"), (m8, "Lab 8"),
                  (np.clip(diff * 50, 0, 255).astype(np.uint8),
                   f"|difference| × 50 (max {diff.max()})")]
        for ax, (im, title) in zip(row, panels):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_title(f"{name}: {title}" if title == "input" else title)
            ax.axis("off")
    _save(fig, path, tight=False)
    return fig


def plt_subplots(size: tuple[float, float]):
    """One-axes figure of the given size in inches.

    Parameters
    ----------
    size : tuple of float

    Returns
    -------
    tuple
        (figure, axes).
    """
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=size)


def _save(fig: matplotlib.figure.Figure, path: Path | None, tight: bool = True) -> None:
    """Save a figure when a path is given.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : Path or None
    tight : bool
        Call ``tight_layout`` first (not for figures with constrained layout).
    """
    if tight:
        fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
