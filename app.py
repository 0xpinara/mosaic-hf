"""app.py - Gradio web interface for the mosaic generator (CS5130 Lab 8)

    python app.py      then open http://localhost:7860

Same features as the Lab 1 app, now built on the mosaic_generator package.
The photo tiles are loaded once at startup, and every result shows how long
each step took. A checkbox also runs the Lab 1 code on the same input, for a
side-by-side timing.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import gradio as gr
import numpy as np

from mosaic_generator import MosaicBuilder, MosaicError, MosaicResult, TileManager, config
from mosaic_generator.image_processor import find_copy, fit_long_side, load_image, thumbnail
from mosaic_generator.metrics import similarity
from mosaic_generator.utils import list_image_files

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
HERE = Path(__file__).resolve().parent

try:  # Hugging Face ZeroGPU only starts apps that have a @spaces.GPU function
    import spaces
    zero_gpu = spaces.GPU(duration=10)   # no effect on CPU hardware or locally
except ImportError:
    def zero_gpu(fn: Callable) -> Callable:
        """Run without the spaces package (plain local install).

        Parameters
        ----------
        fn : Callable
            The function that ``spaces.GPU`` would wrap.

        Returns
        -------
        Callable
            ``fn`` itself, unchanged.
        """
        return fn

# --- loaded once at startup and shared by all requests ---------------------
_t0 = perf_counter()
TILES = TileManager(config.TILE_DIR)
# The grid slider allows only 14 cell sizes. Resizing the tiles for all of them now
# (about 0.2 s, 46 MB) means no request ever waits for a cold tile cache.
CELL_SIZES = sorted({config.WORK_SIZE // n for n in
                     range(config.APP_GRID_MIN, config.APP_GRID_MAX + 1, config.APP_GRID_STEP)})
for _side in CELL_SIZES:
    TILES.tiles((_side, _side))
EXAMPLE_FILES = list_image_files(config.EXAMPLES_DIR, (".jpg", ".jpeg", ".png"))
EXAMPLE_NAMES = {p.name for p in EXAMPLE_FILES}
THUMBNAILS = {p.stem: thumbnail(load_image(p)) for p in EXAMPLE_FILES}   # spot copies of examples
STARTUP_SECONDS = perf_counter() - _t0

EXAMPLES = [
    [str(config.EXAMPLES_DIR / name), grid, style, config.DEFAULT_COLORS]
    for name, grid, style in [
        ("astronaut.jpg", 32, "LEGO bricks"),
        ("astronaut.jpg", 48, "ASCII"),
        ("cat.jpg", 96, "Photo tiles"),
        ("coffee.jpg", 40, "Dots"),
        ("rocket.jpg", 48, "Photo tiles"),
        ("hubble.jpg", 64, "Flat colors"),
        ("halo.jpg", 48, "Dots"),
        ("stained_glass.jpg", 64, "LEGO bricks"),
    ]
]
START = "Upload an image or click one of the examples below."
Outputs = tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str]   # what run returns
STEP_NAMES = {"grid": "Cell colors", "palette": "k-means palette", "match": "Tile matching",
              "tiles": "Tile set (startup cache, or drawn for the k colors)",
              "assemble": "Tile placement"}


def source_of(image: np.ndarray, path: str) -> str | None:
    """Name of the example photo an input is a copy of, else None.

    Photo tiles must not rebuild a photo from pieces of itself. As in Lab 1,
    a copy is found by its thumbnail (renamed or resized copies too) or by
    its file name.

    Parameters
    ----------
    image : np.ndarray
        The loaded input, uint8 RGB.
    path : str
        Its file path.

    Returns
    -------
    str or None
    """
    found = find_copy(image, THUMBNAILS)
    if found is None and Path(path).name in EXAMPLE_NAMES:
        found = Path(path).stem
    return found


@dataclass
class Lab1Times:
    """Seconds measured for the Lab 1 code on one input.

    Attributes
    ----------
    mosaic, metrics : float
        Vectorized ``make_mosaic`` and Lab 1's MSE + SSIM, as the Lab 1 app ran them.
    loops, same_steps : float or None
        Photo tiles only: the Lab 1 loop version of the grid steps (the Lab 8
        baseline) and Lab 8 doing the same work (no color shift).
    """

    mosaic: float
    metrics: float
    loops: float | None = None
    same_steps: float | None = None


def time_lab1(image: np.ndarray, work: np.ndarray, grid: tuple[int, int], cells: int,
              style: str, k: int, source: str | None) -> Lab1Times:
    """Run the Lab 1 code on the same input, as the Lab 1 app did.

    Parameters
    ----------
    image : np.ndarray
        The loaded input.
    work : np.ndarray
        The input resized and cropped for the grid (what Lab 8 used).
    grid : tuple of int
        ``(rows, cols)``.
    cells, k : int
        Grid slider value and number of colors.
    style : str
        Tile style.
    source : str or None
        Example photo to leave out of the photo tiles.

    Returns
    -------
    Lab1Times
    """
    if str(HERE / "baseline") not in sys.path:
        sys.path.insert(0, str(HERE / "baseline"))
    import lab1_mosaic   # imported on first use only (it loads scikit-image)

    exclude = f"{source}.jpg" if source else None     # Lab 1 named tiles by file name
    t0 = perf_counter()
    original, _, mosaic = lab1_mosaic.make_mosaic(image, cells, style, k, exclude=exclude)
    t1 = perf_counter()
    lab1_mosaic.mse(original, mosaic), lab1_mosaic.ssim(original, mosaic)
    times = Lab1Times(mosaic=t1 - t0, metrics=perf_counter() - t1)
    if style == config.PHOTO_TILES:
        # inputs prepared outside the timing, as in the Lab 1 speed test
        im, cell = lab1_mosaic.preprocess(image, cells)
        tiles, colors, names = lab1_mosaic.photo_tiles(cell)
        keep = names != exclude
        t2 = perf_counter()
        lab1_mosaic.mosaic_loops(im, cell, colors[keep], tiles[keep])
        t3 = perf_counter()
        MosaicBuilder(TILES, grid_size=grid, color_shift=0).create_mosaic(work, exclude=source)
        times.loops, times.same_steps = t3 - t2, perf_counter() - t3
    return times


def ms(seconds: float) -> str:
    """Format seconds as milliseconds.

    Parameters
    ----------
    seconds : float
        A duration in seconds.

    Returns
    -------
    str
        For example ``'2.4 ms'``.
    """
    return f"{1000 * seconds:.1f} ms"


def describe(result: MosaicResult, scores: dict[str, float], steps: list[tuple[str, float]],
             total: float, source: str | None, lab1: Lab1Times | None) -> str:
    """Markdown with the grid, the scores and the time of every step.

    Parameters
    ----------
    result : MosaicResult
    scores : dict of str to float
        ``{"mse": ..., "ssim": ...}``.
    steps : list of (str, float)
        Step name and seconds, in order.
    total : float
        Wall-clock seconds for the whole request.
    source : str or None
        Example photo whose tiles were left out.
    lab1 : Lab1Times or None
        Lab 1 times, if they were measured.

    Returns
    -------
    str
    """
    rows, cols = result.grid_size
    cell_h, cell_w = result.cell_shape
    if result.style == config.PHOTO_TILES:
        left_out = int(np.count_nonzero(TILES.sources == source)) if source else 0
        tiles = f"{len(TILES) - left_out} of {len(TILES)} photo tiles"
    else:
        tiles = f"k-means palette of {len(result.tile_colors)} colors"
    mosaic_time = sum(result.timings.values())
    metric_time = dict(steps)["MSE + SSIM"]
    text = (
        "| Grid | Cell size | Tiles | MSE | SSIM |\n|---|---|---|---|---|\n"
        f"| {cols} × {rows} | {cell_w} × {cell_h} px | {tiles} | {scores['mse']:.1f} "
        f"| {scores['ssim']:.3f} |\n\n"
        f"**Mosaic: {ms(mosaic_time)}**, total with loading and metrics: {ms(total)}. "
        f"The {len(TILES)} tiles were loaded and resized for all {len(CELL_SIZES)} grid sizes "
        f"once, at startup ({ms(STARTUP_SECONDS)}).\n\n"
        "| Step | Time |\n|---|---|\n"
        + "".join(f"| {name} | {ms(sec)} |\n" for name, sec in steps)
        + f"| **Total** | **{ms(total)}** |\n\n"
    )
    if lab1:
        if lab1.loops is not None:
            text += (f"**Lab 1 loop version (the Lab 8 baseline):** cell colors, matching and "
                     f"tile placement in {ms(lab1.loops)}. Lab 8 does the same work in "
                     f"{ms(lab1.same_steps)}: **{lab1.loops / lab1.same_steps:.1f}× faster**.\n\n")
        text += (f"**Lab 1 vectorized code** (`make_mosaic`, as the Lab 1 app ran it): mosaic "
                 f"{ms(lab1.mosaic)} ({lab1.mosaic / mosaic_time:.1f}× slower than Lab 8), "
                 f"MSE + SSIM {ms(lab1.metrics)} ({lab1.metrics / metric_time:.1f}× slower).")
        if result.style == config.PHOTO_TILES:
            text += (" The first Lab 1 run for each cell size also re-reads and cuts the 7 "
                     "photos; run it again to see the warm time.")
        text += "\n\n"
    return text + ("Both scores compare the mosaic with the resized original. "
                   "Lower MSE is better; SSIM goes up to 1 (identical images).")


@zero_gpu
def run(path: str | None, cells: float, style: str, k: float,
        compare: bool = False) -> Outputs:
    """Make the mosaic for the current inputs.

    Parameters
    ----------
    path : str or None
        Uploaded image file.
    cells : float
        Grid slider: number of tiles along the long side.
    style : str
        Tile set.
    k : float
        Number of colors for the k-means styles.
    compare : bool
        Also time the Lab 1 code.

    Returns
    -------
    tuple
        Original, segmented view and mosaic (uint8 arrays), and the info text.
    """
    if path is None:
        return None, None, None, START
    cells, k = int(cells), int(k)
    try:
        t0 = perf_counter()
        image = load_image(path)
        t1 = perf_counter()
        work, grid = fit_long_side(image, cells)
        source = source_of(image, path)
        t2 = perf_counter()
        result = MosaicBuilder(TILES, grid_size=grid, style=style, n_colors=k).build(
            work, exclude=source)
        t3 = perf_counter()
        segmented = result.segmented
        t4 = perf_counter()
        scores = similarity(result.original, result.mosaic)
        t5 = perf_counter()
        lab1 = time_lab1(image, work, grid, cells, style, k, source) if compare else None
    except (MosaicError, OSError) as e:
        raise gr.Error(f"Could not make a mosaic from this image: {e}") from e

    steps = [("Load image", t1 - t0), ("Resize + crop", t2 - t1)]
    steps += [(STEP_NAMES[name], sec) for name, sec in result.timings.items()]
    steps += [("Segmented view", t4 - t3), ("MSE + SSIM", t5 - t4)]
    text = describe(result, scores, steps, t5 - t0, source, lab1)
    return result.original, segmented, result.mosaic, text


with gr.Blocks(title="Image Mosaic Generator") as demo:
    gr.Markdown(
        "# Image Mosaic Generator\n"
        "Upload a picture and it gets rebuilt out of small tiles. The image is split into a grid, "
        "the mean color of every cell is matched to the closest tile (CIELAB, k-d tree), and the "
        "tiles are placed in one vectorized step. Lab 8 version: profiled, optimized and modular; "
        "the time of every step is shown under the result."
    )
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(EXAMPLES[0][0], type="filepath", image_mode=None,
                             label="Input image", height=300)
            grid = gr.Slider(config.APP_GRID_MIN, config.APP_GRID_MAX,
                             value=config.APP_DEFAULT_GRID, step=config.APP_GRID_STEP,
                             label="Grid size", info="Number of tiles along the longer side")
            tile_set = gr.Dropdown(list(config.STYLES), value="LEGO bricks", label="Tile set",
                                   info="Photo tiles are small photos; the others use the k colors")
            k = gr.Slider(config.MIN_COLORS, config.MAX_COLORS, value=config.DEFAULT_COLORS,
                          step=1, label="Number of colors (k)",
                          info="Color categories found by k-means (not used by Photo tiles)")
            compare = gr.Checkbox(False, label="Also time the Lab 1 code",
                                  info="Runs the old code on the same input for comparison")
            button = gr.Button("Make mosaic", variant="primary")
        with gr.Column(scale=2):
            with gr.Row():
                original = gr.Image(label="Original (resized and cropped)", height=300,
                                    format="png")
                segmented = gr.Image(label="Segmented (color of each cell's tile)", height=300,
                                     format="png")
            mosaic = gr.Image(label="Mosaic", height=520, format="png")
            info = gr.Markdown(START)

    inputs = [image, grid, tile_set, k, compare]
    outputs = [original, segmented, mosaic, info]
    gr.Examples(EXAMPLES, inputs=inputs[:4], outputs=outputs, fn=run,
                run_on_click=True, cache_examples=False)

    # update after every change (sliders when they are let go); a change made while a
    # mosaic is being computed runs again afterwards with the new settings
    gr.on([button.click, image.input, tile_set.select, grid.release, k.release, compare.input],
          run, inputs, outputs, trigger_mode="always_last")
    demo.load(run, inputs, outputs)   # show the first example's mosaic right away


if __name__ == "__main__":
    demo.launch(allowed_paths=[str(config.EXAMPLES_DIR)])
