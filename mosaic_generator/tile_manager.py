"""Tile loading, caching and color features.

``TileManager`` serves photo tiles from a folder. ``PatternTiles`` draws
the four Lab 1 styles (LEGO bricks, Flat colors, Dots, ASCII).
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import config
from .image_processor import center_crop
from .utils import (InvalidInputError, NearestColor, Stopwatch, TileLoadError, check_int,
                    check_matcher, list_image_files, make_matcher, rgb_to_lab)

logger = logging.getLogger(__name__)


# --- photo tiles -----------------------------------------------------------

@dataclass(frozen=True)
class TileSet:
    """All tiles at one cell size, with their color features.

    Attributes
    ----------
    images : np.ndarray
        uint8, shape (N, h, w, 3), read-only.
    mean_rgb : np.ndarray
        float64, shape (N, 3): mean RGB color of each tile.
    mean_lab : np.ndarray
        float32, shape (N, 3): the same colors in CIELAB.
    """

    images: np.ndarray
    mean_rgb: np.ndarray
    mean_lab: np.ndarray

    @classmethod
    def from_images(cls, images: np.ndarray) -> TileSet:
        """Compute the color features of a tile stack.

        Integer sums give exact means, equal to ``images.mean(axis=(1, 2))``
        (the Lab 1 code), without a float copy: first over the rows of each
        tile (uint32 is enough), then over its columns (uint64).

        Parameters
        ----------
        images : np.ndarray
            uint8, shape (N, h, w, 3).

        Returns
        -------
        TileSet
        """
        n, h, w, _ = images.shape
        row_sums = images.reshape(n, h, w * 3).sum(axis=1, dtype=np.uint32)
        mean_rgb = row_sums.reshape(n, w, 3).sum(axis=1, dtype=np.uint64) / (h * w)
        mean_lab = rgb_to_lab(mean_rgb)
        for array in (images, mean_rgb, mean_lab):
            array.setflags(write=False)    # shared by all requests: never modify
        return cls(images, mean_rgb, mean_lab)

    def __len__(self) -> int:
        """Return the number of tiles."""
        return len(self.images)


@dataclass
class _SizeEntry:
    """Cache entry for one cell size: the tiles and one matcher per exclusion set."""

    tileset: TileSet
    matchers: dict[tuple[str, ...], tuple[NearestColor, np.ndarray | None]] = field(
        default_factory=dict)


class TileManager:
    """Loads photo tiles once and serves them at any cell size.

    The tile files are read from disk only here, in ``__init__``. For each
    cell size, the resized tiles, their mean colors and a nearest-color
    matcher are made on first use and cached (least recently used sizes
    are dropped first). Later requests do no file I/O and no feature
    extraction.

    A tile named ``"cat__02_05.png"`` comes from the source photo ``"cat"``.
    ``match`` can leave out all tiles of a source, so a photo is never
    rebuilt from pieces of itself.

    Parameters
    ----------
    tile_directory : str or Path
        Folder with the tile images (not searched recursively).
    tile_size : int
        Tiles that are not ``tile_size`` x ``tile_size`` px are
        center-cropped to a square and resized on load.
    matcher : str
        Nearest-color method: ``"kdtree"``, ``"matmul"`` or ``"broadcast"``.
    cache_entries : int
        Number of cell sizes kept in memory.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist.
    TileLoadError
        If no file in the folder is a readable image.

    Example
    -------
    >>> tm = TileManager("tiles/")
    >>> len(tm), tm.tiles((16, 16)).images.shape
    (592, (592, 16, 16, 3))
    """

    def __init__(self, tile_directory: str | Path = config.TILE_DIR,
                 tile_size: int = config.TILE_SIZE,
                 matcher: str = config.DEFAULT_MATCHER,
                 cache_entries: int = config.TILE_CACHE_ENTRIES) -> None:
        """Load and check all tiles. See the class docstring for the parameters."""
        self.tile_directory = Path(tile_directory)
        self.tile_size = check_int("tile_size", tile_size, config.MIN_CELL_PX, 1024)
        check_matcher(matcher)
        self.matcher = matcher
        self._cache_entries = check_int("cache_entries", cache_entries, 1, 1024)
        self._sets: OrderedDict[tuple[int, int], _SizeEntry] = OrderedDict()
        self._lock = threading.Lock()

        watch = Stopwatch()
        self.images, self.names, self.sources, self.skipped = self._load_folder()
        self._source_set = frozenset(self.sources.tolist())
        # features at the stored size, computed once now; this also builds OpenCV's
        # CIELAB tables (about 60 ms on first use), so no request has to wait for it
        self.tiles((self.tile_size, self.tile_size))
        self.load_seconds = watch.lap("load")
        logger.info("loaded %d tiles from %s in %.0f ms (%d skipped)", len(self),
                    self.tile_directory, 1000 * self.load_seconds, len(self.skipped))

    def __len__(self) -> int:
        """Return the number of loaded tiles."""
        return len(self.images)

    def __repr__(self) -> str:
        """Short description with the tile count and the folder."""
        return (f"TileManager({len(self)} tiles from '{self.tile_directory}', "
                f"{len(self.source_names)} sources, matcher='{self.matcher}')")

    @property
    def source_names(self) -> list[str]:
        """list of str: names of the photos the tiles come from, sorted."""
        return sorted(self._source_set)

    def tiles(self, cell_shape: tuple[int, int]) -> TileSet:
        """All tiles resized to one cell size, with their mean colors.

        Parameters
        ----------
        cell_shape : tuple of int
            ``(cell_h, cell_w)`` in pixels.

        Returns
        -------
        TileSet
            Cached: the same object is returned for the same size.
        """
        return self._entry(cell_shape).tileset

    def clear_cache(self) -> None:
        """Forget all resized tile sets and matchers (the loaded tiles stay).

        The next request at each cell size is then a cold start again,
        which the benchmarks use to time it.
        """
        with self._lock:
            self._sets.clear()

    def match(self, colors_lab: np.ndarray, cell_shape: tuple[int, int],
              exclude: str | Iterable[str] | None = None) -> np.ndarray:
        """Index of the closest tile for every color (distance in CIELAB).

        Parameters
        ----------
        colors_lab : np.ndarray
            Query colors in CIELAB, shape (N, 3).
        cell_shape : tuple of int
            ``(cell_h, cell_w)``: selects the tile colors at this size.
        exclude : str or iterable of str, optional
            Source names whose tiles must not be used. Unknown names are
            ignored.

        Returns
        -------
        np.ndarray
            int, shape (N,): indices into ``tiles(cell_shape)``.

        Raises
        ------
        InvalidInputError
            If the exclusion leaves no tiles.
        """
        colors_lab = np.asarray(colors_lab, dtype=np.float32).reshape(-1, 3)
        entry = self._entry(cell_shape)
        key = self._exclude_key(exclude)
        with self._lock:
            cached = entry.matchers.get(key)
        if cached is None:
            cached = self._build_matcher(entry.tileset, key)
            with self._lock:
                cached = entry.matchers.setdefault(key, cached)
        matcher, index = cached
        nearest = matcher.query(colors_lab)
        return nearest if index is None else index[nearest]

    # --- internals ---------------------------------------------------------

    def _load_folder(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
        """Read every tile file once; unreadable files are skipped with a warning.

        Returns
        -------
        images : np.ndarray
            uint8, shape (N, tile_size, tile_size, 3), read-only.
        names, sources : np.ndarray
            str, shape (N,): file stem and source photo of each tile.
        skipped : list of (str, str)
            File name and reason for every file that could not be used.

        Raises
        ------
        FileNotFoundError, TileLoadError
        """
        files = list_image_files(self.tile_directory)
        images, names, skipped = [], [], []
        for path in files:                    # the only loop over tiles; runs once
            try:
                images.append(_read_tile(path, self.tile_size))
                names.append(path.stem)
            except (OSError, ValueError, cv2.error) as e:
                skipped.append((path.name, str(e)))
                logger.warning("skipping tile %s: %s", path.name, e)
        if not images:
            raise TileLoadError(
                f"no usable tiles in {self.tile_directory}: {len(files)} image files found, "
                f"{len(skipped)} unreadable. Run 'python scripts/build_tiles.py' to make tiles.")
        stack = np.stack(images)
        stack.setflags(write=False)
        sources = np.array([n.split(config.SOURCE_SEPARATOR)[0] for n in names])
        return stack, np.array(names), sources, skipped

    def _entry(self, cell_shape: tuple[int, int]) -> _SizeEntry:
        """Cached tiles for one cell size (made on first use).

        Parameters
        ----------
        cell_shape : tuple of int

        Returns
        -------
        _SizeEntry
        """
        h, w = (check_int("cell height", cell_shape[0], 1, config.MAX_IMAGE_SIDE),
                check_int("cell width", cell_shape[1], 1, config.MAX_IMAGE_SIDE))
        key = (h, w)
        with self._lock:
            entry = self._sets.get(key)
            if entry is not None:
                self._sets.move_to_end(key)
                return entry
        entry = _SizeEntry(TileSet.from_images(self._resize_all(h, w)))   # outside the lock
        with self._lock:
            entry = self._sets.setdefault(key, entry)
            self._sets.move_to_end(key)
            while len(self._sets) > 1 and (len(self._sets) > self._cache_entries
                                           or self._cache_bytes() > config.MAX_TILE_CACHE_BYTES):
                self._sets.popitem(last=False)
        return entry

    def _cache_bytes(self) -> int:
        """Memory used by the cached tile sets (call with the lock held).

        Returns
        -------
        int
        """
        return sum(e.tileset.images.nbytes for e in self._sets.values())

    def _resize_all(self, h: int, w: int) -> np.ndarray:
        """Resize all tiles to h x w px: area averaging to shrink, bicubic to grow.

        Parameters
        ----------
        h, w : int

        Returns
        -------
        np.ndarray
            uint8, shape (N, h, w, 3).

        Raises
        ------
        InvalidInputError
            If the resized set would exceed ``config.MAX_TILESET_BYTES``.
        """
        if (h, w) == (self.tile_size, self.tile_size):
            return self.images
        need = len(self.images) * h * w * 3
        if need > config.MAX_TILESET_BYTES:
            raise InvalidInputError(
                f"cells of {w}x{h} px would need {need / 2**20:.0f} MiB of resized tiles "
                f"(limit {config.MAX_TILESET_BYTES / 2**20:.0f} MiB); use a finer grid or a "
                f"smaller image")
        shrink = h * w < self.tile_size ** 2
        interp = cv2.INTER_AREA if shrink else cv2.INTER_CUBIC
        # one cv2.resize per tile, once per cell size (the result is cached)
        return np.stack([cv2.resize(t, (w, h), interpolation=interp) for t in self.images])

    def _exclude_key(self, exclude: str | Iterable[str] | None) -> tuple[str, ...]:
        """Normalize an exclusion to a sorted tuple of known source names.

        Parameters
        ----------
        exclude : str, iterable of str or None

        Returns
        -------
        tuple of str
            Empty when nothing known is excluded.
        """
        if exclude is None:
            return ()
        names = {exclude} if isinstance(exclude, str) else set(exclude)
        return tuple(sorted(names & self._source_set))

    def _build_matcher(self, tileset: TileSet,
                       key: tuple[str, ...]) -> tuple[NearestColor, np.ndarray | None]:
        """Matcher over the tiles that are not excluded.

        Parameters
        ----------
        tileset : TileSet
        key : tuple of str
            Excluded sources.

        Returns
        -------
        matcher : NearestColor
        index : np.ndarray or None
            Maps the matcher's point indices back to tile indices.

        Raises
        ------
        InvalidInputError
            If nothing is left after the exclusion.
        """
        if not key:
            return make_matcher(tileset.mean_lab, self.matcher), None
        index = np.flatnonzero(~np.isin(self.sources, key))
        if len(index) == 0:
            raise InvalidInputError(f"excluding {list(key)} leaves no tiles")
        return make_matcher(tileset.mean_lab[index], self.matcher), index


def _read_tile(path: Path, size: int) -> np.ndarray:
    """Read one tile file as an RGB square of size x size px.

    Parameters
    ----------
    path : Path
    size : int

    Returns
    -------
    np.ndarray
        uint8, shape (size, size, 3).

    Raises
    ------
    ValueError
        If the file is empty or not a readable image.
    """
    data = np.fromfile(path, dtype=np.uint8)      # works with non-ASCII paths
    if data.size == 0:
        raise ValueError("file is empty")
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)    # gray -> 3 channels, alpha dropped
    if bgr is None:
        raise ValueError("not a readable image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if (h, w) != (size, size):
        side = min(h, w)
        rgb = center_crop(rgb, side, side)
        interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
        rgb = cv2.resize(np.ascontiguousarray(rgb), (size, size), interpolation=interp)
    return rgb


# --- drawn tiles (Lab 1 styles) -------------------------------------------

class PatternTiles:
    """Draws one tile per palette color for the styles that use k-means.

    Each style has gray-level layers (shading, highlight, mask) that are
    drawn once per cell size and cached. The k palette colors are then
    broadcast against these layers, so all k tiles are made in one step.

    Example
    -------
    >>> tiles = PatternTiles().render("LEGO bricks", np.array([[200, 30, 30]]), (32, 32))
    >>> tiles.shape, tiles.dtype
    ((1, 32, 32, 3), dtype('uint8'))
    """

    STYLES = ("LEGO bricks", "Flat colors", "Dots", "ASCII")

    def render(self, style: str, palette: np.ndarray, cell_shape: tuple[int, int]) -> np.ndarray:
        """Make the tiles of one style.

        Parameters
        ----------
        style : str
            One of ``PatternTiles.STYLES``.
        palette : np.ndarray
            RGB colors 0..255, shape (k, 3).
        cell_shape : tuple of int
            ``(cell_h, cell_w)``.

        Returns
        -------
        np.ndarray
            uint8, shape (k, cell_h, cell_w, 3): tile i has color i.

        Raises
        ------
        InvalidInputError
            If the style is unknown.
        """
        h, w = cell_shape
        palette = np.asarray(palette, dtype=np.float32)
        col = palette[:, None, None, :]                         # (k, 1, 1, 3)
        if style == "Flat colors":
            tiles = np.broadcast_to(col, (len(palette), h, w, 3))
        elif style == "LEGO bricks":
            shade, light = _lego_layers(h, w)
            tiles = col * shade[:, :, None] + light[:, :, None]
        elif style == "Dots":
            mask, spot = _dot_layers(h, w)
            m = mask[:, :, None]
            tiles = col * m + config.DOT_BACKGROUND * (1 - m) + spot[:, :, None]
        elif style == "ASCII":
            # intensity thresholding: brighter cells get characters with more ink
            brightness = palette @ np.array(config.LUMA_WEIGHTS)
            level = (brightness * len(config.ASCII_CHARS) / 256).astype(int)
            m = _ascii_masks(h, w)[level][..., None]
            ink = np.minimum(col * config.ASCII_INK_GAIN, 255)
            tiles = ink * m + config.ASCII_BACKGROUND * col * (1 - m)
        else:
            raise InvalidInputError(f"unknown pattern style {style!r}; choose one of {self.STYLES}")
        return np.clip(tiles, 0, 255).round().astype(np.uint8)


def _shrink(layer: np.ndarray, h: int, w: int) -> np.ndarray:
    """Resize a drawn layer to the cell size with area averaging.

    Parameters
    ----------
    layer : np.ndarray
        float32, shape (PATTERN_SIZE, PATTERN_SIZE).
    h, w : int

    Returns
    -------
    np.ndarray
        float32, shape (h, w), read-only.
    """
    out = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA)
    out.setflags(write=False)
    return out


def _px(value: float) -> int:
    """Scale a coordinate from the 128 px design canvas to ``PATTERN_SIZE``.

    Parameters
    ----------
    value : float

    Returns
    -------
    int
    """
    return round(value * config.PATTERN_SIZE / 128)


@lru_cache(maxsize=64)
def _lego_layers(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """A 1x1 brick seen from above: lit top/left edges, dark bottom/right
    edges, and a round stud with a shadow and a shiny spot.
    A tile is ``color * shade + light``.

    Parameters
    ----------
    h, w : int
        Cell size.

    Returns
    -------
    shade, light : np.ndarray
        float32, shape (h, w).
    """
    s, edge = config.PATTERN_SIZE, _px(7)
    shade = np.ones((s, s), np.float32)
    shade[:edge] = shade[:, :edge] = 1.15
    shade[-edge:] = shade[:, -edge:] = 0.7
    cv2.circle(shade, (_px(70), _px(71)), _px(36), 0.62, -1)   # shadow under the stud
    cv2.circle(shade, (_px(64), _px(64)), _px(36), 1.06, -1)   # the stud
    light = np.zeros((s, s), np.float32)
    light[:edge] = light[:, :edge] = 12
    spot = np.zeros((s, s), np.float32)
    cv2.circle(spot, (_px(51), _px(51)), _px(13), 55, -1)      # shiny spot on the stud
    light += cv2.GaussianBlur(spot, (0, 0), 5 * s / 128)
    return _shrink(shade, h, w), _shrink(light, h, w)


@lru_cache(maxsize=64)
def _dot_layers(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """A round bead on a dark background (like an LED board) with a highlight.

    Parameters
    ----------
    h, w : int
        Cell size.

    Returns
    -------
    mask, spot : np.ndarray
        float32, shape (h, w): bead coverage (0..1) and highlight (0..70).
    """
    s = config.PATTERN_SIZE
    mask = np.zeros((s, s), np.float32)
    cv2.circle(mask, (_px(64), _px(64)), _px(56), 1.0, -1)
    spot = np.zeros((s, s), np.float32)
    cv2.circle(spot, (_px(49), _px(49)), _px(14), 70, -1)
    spot = cv2.GaussianBlur(spot, (0, 0), 7 * s / 128) * mask
    return _shrink(mask, h, w), _shrink(spot, h, w)


@lru_cache(maxsize=64)
def _ascii_masks(h: int, w: int) -> np.ndarray:
    """One ink mask per character of ``config.ASCII_CHARS``, least ink first.

    Parameters
    ----------
    h, w : int
        Cell size.

    Returns
    -------
    np.ndarray
        float32, shape (len(ASCII_CHARS), h, w), read-only.
    """
    s = config.PATTERN_SIZE
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 3.8 * s / 128, _px(10)
    masks = []
    for char in config.ASCII_CHARS:          # 11 characters, once per cell size
        m = np.zeros((s, s), np.float32)
        (tw, th), _ = cv2.getTextSize(char, font, scale, thick)
        cv2.putText(m, char, ((s - tw) // 2, (s + th) // 2), font, scale, 1.0, thick)
        masks.append(_shrink(m, h, w))
    masks = np.array(masks)
    masks = masks[np.argsort(masks.mean(axis=(1, 2)))]
    masks.setflags(write=False)
    return masks
