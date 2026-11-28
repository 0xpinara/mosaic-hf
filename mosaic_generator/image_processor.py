"""Image loading, resizing and grid operations.

All grid functions work on whole arrays with reshape, slicing and
broadcasting. None of them loops over cells or pixels.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config
from .utils import InvalidInputError, as_grid_size, check_int

logger = logging.getLogger(__name__)

# --- loading ---------------------------------------------------------------

def load_image(source: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Read an image and return it as a uint8 RGB array.

    For files: phone photos are turned the right way up (EXIF), 16-bit and
    float images are scaled to 0-255 by the same rules as ``ensure_rgb``,
    and transparent parts (alpha channel or a PNG transparency color) are
    put on white. Arrays go through ``ensure_rgb``.

    Parameters
    ----------
    source : str, Path, PIL.Image.Image or np.ndarray
        File path, PIL image or array.

    Returns
    -------
    np.ndarray
        uint8, shape (H, W, 3).

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    InvalidInputError
        If the file is not an image or the type is not supported.

    Example
    -------
    >>> img = load_image("examples/cat.jpg")
    >>> img.dtype, img.shape[2]
    (dtype('uint8'), 3)
    """
    if isinstance(source, np.ndarray):
        return ensure_rgb(source)
    if isinstance(source, Image.Image):
        return _pil_to_rgb(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        try:
            with Image.open(path) as im:
                return _pil_to_rgb(im)
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise InvalidInputError(f"cannot read {path.name} as an image: {e}") from e
    raise InvalidInputError(f"unsupported image type: {type(source).__name__}")


def _pil_to_rgb(im: Image.Image) -> np.ndarray:
    """Convert a PIL image of any mode to a uint8 RGB array.

    Parameters
    ----------
    im : PIL.Image.Image

    Returns
    -------
    np.ndarray
        uint8, shape (H, W, 3).
    """
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I") or im.mode == "F":     # 16/32-bit gray: same rules as arrays
        im = Image.fromarray(_to_uint8(np.asarray(im)))
    if im.mode in ("RGBA", "LA", "P", "PA") or "transparency" in im.info:
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA"))
    return np.asarray(im.convert("RGB"))


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Return an image as a C-contiguous uint8 RGB array.

    Gray images get 3 equal channels and the alpha channel is dropped.
    Float images whose values are all <= 1 are taken as 0..1 and scaled to
    0..255; other floats are taken as 0..255 and clipped. NaN becomes 0.
    Integer images with values above 255 are scaled by their maximum (as
    Lab 1 did for 16-bit files).

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W), (H, W, 1), (H, W, 3) or (H, W, 4).

    Returns
    -------
    np.ndarray
        uint8, shape (H, W, 3). The input itself if it is already in this form.

    Raises
    ------
    InvalidInputError
        If the array is not an image or is empty.
    """
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4):
        raise InvalidInputError(
            f"expected an image of shape (H, W), (H, W, 3) or (H, W, 4), got {a.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise InvalidInputError(f"image is empty: shape {a.shape}")
    if a.dtype != np.uint8:
        a = _to_uint8(a)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.shape[2] == 4:
        a = a[:, :, :3]
    return np.ascontiguousarray(a)


def _to_uint8(a: np.ndarray) -> np.ndarray:
    """Scale a bool, integer or float array to uint8.

    Parameters
    ----------
    a : np.ndarray

    Returns
    -------
    np.ndarray
        uint8, same shape.

    Raises
    ------
    InvalidInputError
        For complex or object arrays.
    """
    if a.dtype == np.bool_:
        return a.astype(np.uint8) * 255
    if np.issubdtype(a.dtype, np.floating):
        a = np.nan_to_num(a.astype(np.float32))
        scale = 255.0 if a.max() <= 1.0 else 1.0
        return np.clip(a * scale, 0, 255).round().astype(np.uint8)
    if np.issubdtype(a.dtype, np.integer):
        top = int(a.max())
        if top > 255:
            a = np.round(a.astype(np.float32) * (255.0 / top))
        return np.clip(a, 0, 255).astype(np.uint8)
    raise InvalidInputError(f"unsupported pixel type: {a.dtype}")


def check_image(image: np.ndarray) -> np.ndarray:
    """Check that an image is a usable RGB array of a sensible size.

    Parameters
    ----------
    image : np.ndarray
        Any image ``ensure_rgb`` accepts.

    Returns
    -------
    np.ndarray
        uint8 RGB, shape (H, W, 3).

    Raises
    ------
    InvalidInputError
        If the image is not an array, is empty, or a side is longer than
        ``config.MAX_IMAGE_SIDE``.
    """
    if not isinstance(image, np.ndarray):
        raise InvalidInputError(
            f"image must be a NumPy array (use load_image for files), got {type(image).__name__}")
    if image.ndim >= 2 and max(image.shape[:2]) > config.MAX_IMAGE_SIDE:   # before any copy
        raise InvalidInputError(
            f"image is {image.shape[1]}x{image.shape[0]} px; the longest allowed side is "
            f"{config.MAX_IMAGE_SIDE} px")
    return ensure_rgb(image)


# --- resizing and cropping -------------------------------------------------

def resize(image: np.ndarray, width: int, height: int,
           interpolation: int | None = None) -> np.ndarray:
    """Resize with the right filter: area averaging to shrink, bicubic to grow.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, C).
    width, height : int
        Target size in pixels.
    interpolation : int, optional
        OpenCV flag. By default ``INTER_AREA`` when the pixel count goes
        down and ``INTER_CUBIC`` when it goes up.

    Returns
    -------
    np.ndarray
        Shape (height, width, C). The input itself if the size is unchanged.
    """
    h, w = image.shape[:2]
    if (w, h) == (width, height):
        return image
    if interpolation is None:
        interpolation = cv2.INTER_AREA if width * height < w * h else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interpolation)


def center_crop(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Cut a centered window out of an image (a view, no copy).

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, ...).
    height, width : int
        Window size, at most the image size.

    Returns
    -------
    np.ndarray
        View of shape (height, width, ...).
    """
    h, w = image.shape[:2]
    top, left = (h - height) // 2, (w - width) // 2
    return image[top:top + height, left:left + width]


def center_square(image: np.ndarray) -> np.ndarray:
    """Largest centered square of an image (a view).

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, ...).

    Returns
    -------
    np.ndarray
        View of shape (S, S, ...) with S = min(H, W).
    """
    side = min(image.shape[:2])
    return center_crop(image, side, side)


def fit_long_side(image: np.ndarray, cells_long: int,
                  work_size: int = config.WORK_SIZE) -> tuple[np.ndarray, tuple[int, int]]:
    """Lab 1 preprocessing used by the web app.

    Each cell is ``work_size // cells_long`` px. The image is resized once so
    its long side holds exactly ``cells_long`` cells, and the short side is
    center-cropped to whole cells (less than one cell is lost).

    Parameters
    ----------
    image : np.ndarray
        uint8 RGB, shape (H, W, 3).
    cells_long : int
        Number of cells along the long side.
    work_size : int
        Long side of the working image before rounding to whole cells.

    Returns
    -------
    image : np.ndarray
        Shape (rows * cell, cols * cell, 3).
    grid_size : tuple of int
        ``(rows, cols)``.

    Raises
    ------
    InvalidInputError
        If the cells would be smaller than ``config.MIN_CELL_PX``.

    Example
    -------
    >>> work, grid = fit_long_side(np.zeros((600, 800, 3), np.uint8), 32)
    >>> work.shape, grid
    ((768, 1024, 3), (24, 32))
    """
    cells_long = check_int("cells_long", cells_long, 1, config.MAX_GRID_CELLS)
    work_size = check_int("work_size", work_size, 1, config.MAX_IMAGE_SIDE)
    cell = work_size // cells_long
    if cell < config.MIN_CELL_PX:
        raise InvalidInputError(
            f"{cells_long} cells on a {work_size} px side gives {cell} px cells; "
            f"the minimum is {config.MIN_CELL_PX} px")
    h, w = image.shape[:2]
    scale = cells_long * cell / max(h, w)
    resized = resize(image, max(cell, round(w * scale)), max(cell, round(h * scale)),
                     cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    rows, cols = resized.shape[0] // cell, resized.shape[1] // cell
    return center_crop(resized, rows * cell, cols * cell), (rows, cols)


# --- grid operations -------------------------------------------------------

def crop_to_grid(image: np.ndarray,
                 grid_size: int | tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Center-crop an image so it splits into equal cells.

    A 32x32 grid on a 512x512 image gives 16x16 px cells and no crop. The
    cell side is ``H // rows`` (and ``W // cols``), so ``H % rows`` rows
    and ``W % cols`` columns are left over; they are cut evenly from both
    sides. That is less than one pixel per cell, but it can be a large part
    of a small image (a warning is logged when more than 10% of a side is
    cut). Resize the image to a multiple of the grid to keep every pixel.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, 3).
    grid_size : int or (int, int)
        ``(rows, cols)``.

    Returns
    -------
    image : np.ndarray
        View of shape (rows * cell_h, cols * cell_w, 3).
    cell_shape : tuple of int
        ``(cell_h, cell_w)`` in pixels.

    Raises
    ------
    InvalidInputError
        If the cells would be smaller than ``config.MIN_CELL_PX``.
    """
    rows, cols = as_grid_size(grid_size)
    h, w = image.shape[:2]
    cell_h, cell_w = h // rows, w // cols
    if min(cell_h, cell_w) < config.MIN_CELL_PX:
        raise InvalidInputError(
            f"a {rows}x{cols} grid is too fine for a {w}x{h} px image: cells would be "
            f"{cell_w}x{cell_h} px (minimum {config.MIN_CELL_PX} px). "
            f"Use a smaller grid or a larger image.")
    if rows * cell_h < 0.9 * h or cols * cell_w < 0.9 * w:
        logger.warning("cropping a %dx%d px image to %dx%d px to fit a %dx%d grid",
                       w, h, cols * cell_w, rows * cell_h, rows, cols)
    return center_crop(image, rows * cell_h, cols * cell_w), (cell_h, cell_w)


def _grid_of(image: np.ndarray, cell_shape: tuple[int, int]) -> tuple[int, int]:
    """Number of cells ``(rows, cols)``; the image must split exactly.

    Parameters
    ----------
    image : np.ndarray
        Shape (H, W, ...).
    cell_shape : tuple of int
        ``(cell_h, cell_w)``.

    Returns
    -------
    tuple of int

    Raises
    ------
    InvalidInputError
        If H or W is not a multiple of the cell size.
    """
    (h, w), (ch, cw) = image.shape[:2], cell_shape
    if ch <= 0 or cw <= 0 or h % ch or w % cw:
        raise InvalidInputError(
            f"image of {w}x{h} px does not split into {cw}x{ch} px cells; "
            f"call crop_to_grid first")
    return h // ch, w // cw


def split_cells(image: np.ndarray, cell_shape: tuple[int, int]) -> np.ndarray:
    """Cut an image into cells with one reshape (the handout's grid trick).

    Parameters
    ----------
    image : np.ndarray
        Shape (rows * cell_h, cols * cell_w, C).
    cell_shape : tuple of int
        ``(cell_h, cell_w)``.

    Returns
    -------
    np.ndarray
        Shape (rows * cols, cell_h, cell_w, C), cells in row-major order.
    """
    rows, cols = _grid_of(image, cell_shape)
    ch, cw = cell_shape
    c = image.shape[2]
    return image.reshape(rows, ch, cols, cw, c).transpose(0, 2, 1, 3, 4).reshape(-1, ch, cw, c)


def cell_means(image: np.ndarray, cell_shape: tuple[int, int]) -> np.ndarray:
    """Mean color of every cell, from an integral image (summed-area table).

    ``cv2.integral`` makes one pass over the pixels. After that, each cell
    sum is ``S[bottom, right] - S[top, right] - S[bottom, left] + S[top, left]``,
    and strided slicing reads these four corners for all cells at once.
    The sums are exact integers, so the result equals
    ``image.reshape(...).mean(axis=(1, 3))`` (the Lab 1 code) but needs no
    float copy of the whole image. The table uses int32, which is 2x faster
    than float64. For images so large that int32 could overflow (over
    8.4 million pixels), two integer sums (first over the rows of each cell,
    then over its columns) give the same exact result without a full-size
    table.

    Parameters
    ----------
    image : np.ndarray
        uint8, shape (rows * cell_h, cols * cell_w, 3).
    cell_shape : tuple of int
        ``(cell_h, cell_w)``.

    Returns
    -------
    np.ndarray
        float64, shape (rows, cols, 3).
    """
    rows, cols = _grid_of(image, cell_shape)
    ch, cw = cell_shape
    h, w, c = image.shape
    if h * w * 255 < 2 ** 31:
        corners = cv2.integral(image, sdepth=cv2.CV_32S)[::ch, ::cw].astype(np.float64)
        sums = corners[1:, 1:] - corners[:-1, 1:] - corners[1:, :-1] + corners[:-1, :-1]
    else:
        row_sums = image.reshape(rows, ch, w * c).sum(axis=1, dtype=np.uint64)
        sums = row_sums.reshape(rows, cols, cw, c).sum(axis=2).astype(np.float64)
    return sums / (ch * cw)


def assemble_cells(tiles: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Build an image from one tile per cell.

    ``tiles[labels]`` has shape (rows, cols, h, w, C). Moving axis 2 before
    axis 1 puts the pixels in image order, and one reshape gives the image.

    Parameters
    ----------
    tiles : np.ndarray
        Shape (N, h, w, C).
    labels : np.ndarray
        int, shape (rows, cols), values in ``0..N-1``.

    Returns
    -------
    np.ndarray
        Shape (rows * h, cols * w, C), same dtype as ``tiles``.
    """
    rows, cols = labels.shape
    _, h, w, c = tiles.shape
    return tiles[labels].transpose(0, 2, 1, 3, 4).reshape(rows * h, cols * w, c)


def expand_cells(values: np.ndarray, cell_shape: tuple[int, int]) -> np.ndarray:
    """Repeat one value per cell over the whole cell.

    Uses OpenCV's nearest-neighbor resize, which is much faster than
    ``np.repeat`` twice. OpenCV maps output pixel x to ``floor(x / k)`` in
    floating point, which rounds the first pixel of some cells down for a
    few cell sizes (49 px, for example). Each (cells, cell size) pair is
    therefore checked once (cached), and the exact index copy is used where
    OpenCV is not exact.

    Parameters
    ----------
    values : np.ndarray
        Shape (rows, cols, C), any dtype OpenCV can resize (uint8, int16,
        float32, ...), C <= 4.
    cell_shape : tuple of int
        ``(cell_h, cell_w)``.

    Returns
    -------
    np.ndarray
        Shape (rows * cell_h, cols * cell_w, C).
    """
    rows, cols, c = values.shape
    ch, cw = cell_shape
    if _nearest_is_exact(rows, ch) and _nearest_is_exact(cols, cw):
        out = cv2.resize(np.ascontiguousarray(values), (cols * cw, rows * ch),
                         interpolation=cv2.INTER_NEAREST)
        return out.reshape(rows * ch, cols * cw, c)
    return values[np.arange(rows * ch) // ch][:, np.arange(cols * cw) // cw]


@lru_cache(maxsize=1024)
def _nearest_is_exact(cells: int, cell: int) -> bool:
    """True if OpenCV's nearest-neighbor resize puts every pixel in its own cell.

    Parameters
    ----------
    cells : int
        Number of cells along the axis.
    cell : int
        Cell size along the axis, in pixels.

    Returns
    -------
    bool
    """
    index = np.arange(cells, dtype=np.int32).reshape(1, cells)
    mapped = cv2.resize(index, (cells * cell, 1), interpolation=cv2.INTER_NEAREST).ravel()
    return bool(np.array_equal(mapped, np.arange(cells * cell) // cell))


def thumbnail(image: np.ndarray, size: int = config.THUMBNAIL_SIZE) -> np.ndarray:
    """Small float copy of an image, used to recognize copies of a photo.

    Parameters
    ----------
    image : np.ndarray
        uint8 RGB, shape (H, W, 3).
    size : int
        Side of the square thumbnail.

    Returns
    -------
    np.ndarray
        float32, shape (size, size, 3).
    """
    small = cv2.resize(np.ascontiguousarray(image), (size, size), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def find_copy(image: np.ndarray, references: dict[str, np.ndarray],
              threshold: float = config.EXAMPLE_MATCH_THRESHOLD) -> str | None:
    """Name of the reference photo that an image is a copy of, or None.

    Renamed, re-saved or resized copies are found too. The thumbnails of
    different photos differ by 30 or more on average, copies by less than
    15 (measured in Lab 1). All references are compared in one step.

    Parameters
    ----------
    image : np.ndarray
        uint8 RGB, shape (H, W, 3).
    references : dict of str to np.ndarray
        Name to ``thumbnail`` of each reference photo.
    threshold : float
        Largest mean absolute difference that still counts as a copy.

    Returns
    -------
    str or None
    """
    if not references:
        return None
    names = list(references)
    stack = np.stack([references[n] for n in names])               # (R, s, s, 3)
    diff = np.abs(stack - thumbnail(image, stack.shape[1])).mean(axis=(1, 2, 3))
    best = int(diff.argmin())
    return names[best] if diff[best] < threshold else None
