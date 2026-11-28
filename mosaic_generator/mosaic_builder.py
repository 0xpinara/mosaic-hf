"""Main mosaic construction: grid -> cell colors -> matching -> tiles -> image.

``MosaicBuilder`` is the public entry point (a Facade). It hides the image,
tile and metric modules behind three calls: ``build``, ``create_mosaic``
and ``compute_similarity``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np

from . import config, metrics
from .image_processor import assemble_cells, cell_means, check_image, crop_to_grid, expand_cells
from .tile_manager import PatternTiles, TileManager
from .utils import (InvalidInputError, Stopwatch, as_grid_size, check_float, check_int,
                    check_matcher, lab_to_rgb, make_matcher, rgb_to_lab)

STYLE_ALIASES = {
    "photo": config.PHOTO_TILES, "lego": "LEGO bricks", "flat": "Flat colors",
    "dots": "Dots", "ascii": "ASCII",
}


def resolve_style(style: str) -> str:
    """Return the full style name for a name or a short alias.

    Parameters
    ----------
    style : str
        A name from ``config.STYLES`` or an alias such as ``"lego"``
        (not case-sensitive).

    Returns
    -------
    str
        A name from ``config.STYLES``.

    Raises
    ------
    InvalidInputError
        If the style is unknown.

    Example
    -------
    >>> resolve_style("lego")
    'LEGO bricks'
    """
    if isinstance(style, str):
        for name in config.STYLES:
            if style.lower() == name.lower():
                return name
        if style.lower() in STYLE_ALIASES:
            return STYLE_ALIASES[style.lower()]
    raise InvalidInputError(
        f"unknown style {style!r}; choose one of {list(config.STYLES)} "
        f"or an alias {sorted(STYLE_ALIASES)}")


def kmeans_palette(colors: np.ndarray, k: int, seed: int = config.RANDOM_SEED) -> np.ndarray:
    """k color categories from k-means on the cell colors (in CIELAB).

    Same algorithm and parameters as Lab 1, so the palettes are identical.

    Parameters
    ----------
    colors : np.ndarray
        Cell colors, RGB 0..255, any shape ending in 3.
    k : int
        Wanted number of colors. Fewer are returned if the image has fewer
        distinct cell colors.
    seed : int
        Seed for the cell sample and for OpenCV's k-means++ start.

    Returns
    -------
    np.ndarray
        float32, shape (k', 3), RGB 0..255, with k' <= k.
    """
    data = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
    if len(data) > config.KMEANS_SAMPLE:
        # big grids: fit on a random sample of the cells to stay fast
        pick = np.random.default_rng(seed).choice(len(data), config.KMEANS_SAMPLE, replace=False)
        data = data[pick]
    if len(data) == 1:            # cv2.kmeans reads a single row as 3 one-value samples
        data = np.repeat(data, 2, axis=0)
    k = min(k, len(np.unique(data, axis=0)))     # not more clusters than distinct colors
    cv2.setRNGSeed(seed)                          # same palette on every run
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                config.KMEANS_MAX_ITER, config.KMEANS_EPS)
    _, _, centers = cv2.kmeans(rgb_to_lab(data), k, None, criteria,
                               config.KMEANS_ATTEMPTS, cv2.KMEANS_PP_CENTERS)
    return lab_to_rgb(centers)


def shift_toward(mosaic: np.ndarray, delta: np.ndarray, cell_shape: tuple[int, int]) -> np.ndarray:
    """Add one color offset per cell: ``clip(mosaic + round(delta), 0, 255)``.

    The rounded offsets are split into a positive and a negative uint8
    part and spread over their cells with ``expand_cells``. Then a
    saturating ``cv2.add`` and ``cv2.subtract`` give the clipped sum in
    uint8, with no float copy of the image. Lab 1 made two float64 copies
    of the full image for this step.

    Parameters
    ----------
    mosaic : np.ndarray
        uint8, shape (rows * cell_h, cols * cell_w, 3).
    delta : np.ndarray
        float, shape (rows, cols, 3): offset per cell and channel.
    cell_shape : tuple of int
        ``(cell_h, cell_w)``.

    Returns
    -------
    np.ndarray
        uint8, same shape as ``mosaic``.
    """
    offset = np.rint(delta)
    up = expand_cells(np.clip(offset, 0, 255).astype(np.uint8), cell_shape)
    down = expand_cells(np.clip(-offset, 0, 255).astype(np.uint8), cell_shape)
    return cv2.subtract(cv2.add(mosaic, up), down)


def segmented_view(cell_rgb: np.ndarray, cell_shape: tuple[int, int],
                   line_value: int = config.GRID_LINE_VALUE) -> np.ndarray:
    """Every cell filled with the color of its tile, plus dark grid lines.

    Parameters
    ----------
    cell_rgb : np.ndarray
        Shape (rows, cols, 3), RGB 0..255.
    cell_shape : tuple of int
        ``(cell_h, cell_w)``.
    line_value : int
        Gray level of the grid lines.

    Returns
    -------
    np.ndarray
        uint8, shape (rows * cell_h, cols * cell_w, 3).
    """
    flat = np.clip(cell_rgb, 0, 255).round().astype(np.uint8)
    view = expand_cells(flat, cell_shape)
    ch, cw = cell_shape
    view[::ch] = view[:, ::cw] = line_value
    view[-1] = view[:, -1] = line_value
    return view


@dataclass
class MosaicResult:
    """Everything one build makes. All images are uint8 RGB of the same shape.

    Attributes
    ----------
    original : np.ndarray
        Input after cropping to the grid (may be a view of the input).
    mosaic : np.ndarray
        The mosaic.
    labels : np.ndarray
        int, shape (rows, cols): tile (or palette) index of every cell.
    cell_colors : np.ndarray
        float64, shape (rows, cols, 3): mean RGB of every cell.
    tile_colors : np.ndarray
        Shape (n, 3): mean RGB of every tile, or the k-means palette.
    cell_shape : tuple of int
        ``(cell_h, cell_w)`` in pixels.
    style : str
        Tile style used.
    timings : dict of str to float
        Seconds per step, in order: ``grid``, then ``tiles`` and ``match``
        (Photo tiles) or ``palette``, ``match`` and ``tiles`` (k-means
        styles), then ``assemble``.
    """

    original: np.ndarray
    mosaic: np.ndarray
    labels: np.ndarray
    cell_colors: np.ndarray
    tile_colors: np.ndarray
    cell_shape: tuple[int, int]
    style: str
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def grid_size(self) -> tuple[int, int]:
        """tuple of int: ``(rows, cols)``."""
        return self.labels.shape

    @cached_property
    def segmented(self) -> np.ndarray:
        """np.ndarray: the segmented view, made only when it is first used."""
        return segmented_view(self.tile_colors[self.labels], self.cell_shape)


class MosaicBuilder:
    """Turns images into mosaics with fixed settings.

    Parameters
    ----------
    tile_manager : TileManager or None
        Photo tile source. Needed only for the ``"Photo tiles"`` style.
    grid_size : int or (int, int)
        ``(rows, cols)``: cells down and across (32x32 on 512x512 px gives 16x16 px cells).
    style : str
        A name from ``config.STYLES`` or an alias (``"photo"``, ``"lego"``,
        ``"flat"``, ``"dots"``, ``"ascii"``).
    n_colors : int
        Size of the k-means palette (all styles except Photo tiles).
    color_shift : float
        0..1: how far each photo tile moves toward its cell color.
    matcher : str, optional
        Nearest-color method for the palette styles. Default: the tile
        manager's method, else ``config.DEFAULT_MATCHER``.

    Raises
    ------
    InvalidInputError
        If a parameter is out of range.

    Example
    -------
    >>> image = np.full((512, 512, 3), 128, np.uint8)    # any RGB uint8 image
    >>> tile_manager = TileManager(tile_directory="tiles/")
    >>> builder = MosaicBuilder(tile_manager, grid_size=(32, 32))
    >>> mosaic = builder.create_mosaic(image)
    >>> similarity = builder.compute_similarity(image, mosaic)
    """

    def __init__(self, tile_manager: TileManager | None = None,
                 grid_size: int | tuple[int, int] = config.DEFAULT_GRID_SIZE,
                 style: str = config.DEFAULT_STYLE,
                 n_colors: int = config.DEFAULT_COLORS,
                 color_shift: float = config.COLOR_SHIFT,
                 matcher: str | None = None) -> None:
        """Check and store the settings. See the class docstring."""
        if tile_manager is not None and not isinstance(tile_manager, TileManager):
            raise InvalidInputError(
                f"tile_manager must be a TileManager, got {type(tile_manager).__name__}")
        self.grid_size = as_grid_size(grid_size)
        self.style = resolve_style(style)
        if self.style == config.PHOTO_TILES and tile_manager is None:
            raise InvalidInputError("the 'Photo tiles' style needs a TileManager")
        self.tile_manager = tile_manager
        self.n_colors = check_int("n_colors", n_colors, config.MIN_COLORS, config.MAX_COLORS)
        self.color_shift = check_float("color_shift", color_shift, 0.0, 1.0)
        default = tile_manager.matcher if tile_manager is not None else config.DEFAULT_MATCHER
        self.matcher = matcher if matcher is not None else default
        check_matcher(self.matcher)
        self._patterns = PatternTiles()

    def __repr__(self) -> str:
        """Settings in one line."""
        rows, cols = self.grid_size
        return (f"MosaicBuilder(grid_size=({rows}, {cols}), style='{self.style}', "
                f"n_colors={self.n_colors}, color_shift={self.color_shift})")

    def build(self, image: np.ndarray,
              exclude: str | Iterable[str] | None = None) -> MosaicResult:
        """Make a mosaic and keep all intermediate results.

        Steps: crop to the grid, mean color of every cell (integral image),
        nearest tile in CIELAB (k-d tree), then one gather that places all
        tiles. Photo tiles are then moved toward their cell colors.

        Parameters
        ----------
        image : np.ndarray
            RGB, gray or RGBA image, shape (H, W[, C]).
        exclude : str or iterable of str, optional
            Tile sources to leave out (Photo tiles only), for example the
            photo that is being rebuilt.

        Returns
        -------
        MosaicResult

        Raises
        ------
        InvalidInputError
            If the image is not valid or too small for the grid.
        """
        watch = Stopwatch()
        original, cell = crop_to_grid(check_image(image), self.grid_size)
        rows, cols = self.grid_size
        colors = cell_means(original, cell)
        colors_lab = rgb_to_lab(colors).reshape(-1, 3)
        watch.lap("grid")

        if self.style == config.PHOTO_TILES:
            tileset = self.tile_manager.tiles(cell)        # cached; resized on first use
            watch.lap("tiles")
            labels = self.tile_manager.match(colors_lab, cell, exclude).reshape(rows, cols)
            watch.lap("match")
            tile_colors = tileset.mean_rgb
            mosaic = assemble_cells(tileset.images, labels)
            if self.color_shift:
                delta = self.color_shift * (colors - tile_colors[labels])
                mosaic = shift_toward(mosaic, delta, cell)
        else:
            tile_colors = kmeans_palette(colors, self.n_colors)
            watch.lap("palette")
            matcher = make_matcher(rgb_to_lab(tile_colors), self.matcher)
            labels = matcher.query(colors_lab).reshape(rows, cols)
            watch.lap("match")
            tiles = self._patterns.render(self.style, tile_colors, cell)
            watch.lap("tiles")
            mosaic = assemble_cells(tiles, labels)
        watch.lap("assemble")

        return MosaicResult(original=original, mosaic=mosaic, labels=labels,
                            cell_colors=colors, tile_colors=tile_colors, cell_shape=cell,
                            style=self.style, timings=watch.laps)

    def create_mosaic(self, image: np.ndarray,
                      exclude: str | Iterable[str] | None = None) -> np.ndarray:
        """Make a mosaic.

        Parameters
        ----------
        image : np.ndarray
            RGB, gray or RGBA image, shape (H, W[, C]).
        exclude : str or iterable of str, optional
            Tile sources to leave out (see ``build``).

        Returns
        -------
        np.ndarray
            uint8, shape (rows * cell_h, cols * cell_w, 3).
        """
        return self.build(image, exclude).mosaic

    def compute_similarity(self, image: np.ndarray, mosaic: np.ndarray) -> dict[str, float]:
        """Compare a mosaic with its input image.

        The input is cropped to the grid first, exactly as in ``build``, so
        both images have the same shape.

        Parameters
        ----------
        image : np.ndarray
            The input given to ``create_mosaic``.
        mosaic : np.ndarray
            Its mosaic.

        Returns
        -------
        dict of str to float
            ``{"mse": ..., "ssim": ...}``: lower MSE and higher SSIM mean
            a closer match.

        Raises
        ------
        InvalidInputError
            If the shapes do not match.
        """
        original, _ = crop_to_grid(check_image(image), self.grid_size)
        return metrics.similarity(original, mosaic)
