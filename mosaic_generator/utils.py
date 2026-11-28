"""Helpers shared by the other modules: errors, timing, color conversion,
nearest-color search and parameter checks."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import config


# --- errors ----------------------------------------------------------------

class MosaicError(Exception):
    """Base class of all errors raised by this package."""


class InvalidInputError(MosaicError, ValueError):
    """An image or a parameter has the wrong type, shape or range."""


class TileLoadError(MosaicError):
    """No usable tile could be loaded."""


# --- timing ----------------------------------------------------------------

class Stopwatch:
    """Times consecutive steps by name.

    Example
    -------
    >>> watch = Stopwatch()
    >>> _ = sum(range(10_000))
    >>> seconds = watch.lap("sum")
    >>> list(watch.laps)
    ['sum']
    """

    def __init__(self) -> None:
        """Start the clock. ``laps`` maps step names to seconds."""
        self.laps: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> float:
        """Record the time since the previous lap.

        Parameters
        ----------
        name : str
            Step name. Laps with the same name add up.

        Returns
        -------
        float
            Seconds since the previous lap (or since the start).
        """
        now = time.perf_counter()
        elapsed = now - self._last
        self.laps[name] = self.laps.get(name, 0.0) + elapsed
        self._last = now
        return elapsed

    @property
    def total(self) -> float:
        """float: sum of all laps in seconds."""
        return sum(self.laps.values())


# --- parameter checks ------------------------------------------------------

def as_grid_size(grid_size: int | Iterable[int]) -> tuple[int, int]:
    """Check a grid size and return it as ``(rows, cols)``.

    Parameters
    ----------
    grid_size : int or (int, int)
        Cells down and across. One int means a square grid.

    Returns
    -------
    tuple of int
        ``(rows, cols)``, each in ``1..config.MAX_GRID_CELLS``.

    Raises
    ------
    InvalidInputError
        If the value is not one or two positive whole numbers in range.

    Example
    -------
    >>> as_grid_size(32)
    (32, 32)
    """
    try:
        values = (grid_size, grid_size) if _is_int(grid_size) else tuple(grid_size)
    except TypeError:                                   # not an int and not iterable
        values = ()
    if len(values) != 2 or not all(_is_int(v) for v in values):
        raise InvalidInputError(
            f"grid_size must be an int or a pair (rows, cols) of ints, got {grid_size!r}")
    rows, cols = (int(v) for v in values)
    if not (1 <= rows <= config.MAX_GRID_CELLS and 1 <= cols <= config.MAX_GRID_CELLS):
        raise InvalidInputError(
            f"grid_size {rows}x{cols} is out of range: rows and cols must be "
            f"1 to {config.MAX_GRID_CELLS}")
    return rows, cols


def check_int(name: str, value: object, low: int, high: int) -> int:
    """Check that a value is a whole number in ``low..high``.

    Parameters
    ----------
    name : str
        Parameter name, used in the error message.
    value : object
        Value to check.
    low, high : int
        Allowed range, both ends included.

    Returns
    -------
    int
        The value as a Python int.

    Raises
    ------
    InvalidInputError
        If the value is not an int in range.
    """
    if not _is_int(value) or not low <= int(value) <= high:
        raise InvalidInputError(f"{name} must be an int from {low} to {high}, got {value!r}")
    return int(value)


def check_float(name: str, value: object, low: float, high: float) -> float:
    """Check that a value is a real number in ``low..high``.

    Parameters
    ----------
    name : str
        Parameter name, used in the error message.
    value : object
        Value to check (int or float, not bool).
    low, high : float
        Allowed range, both ends included.

    Returns
    -------
    float

    Raises
    ------
    InvalidInputError
        If the value is not a number in range.
    """
    is_number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_))
    if not is_number or not low <= float(value) <= high:
        raise InvalidInputError(f"{name} must be a number from {low} to {high}, got {value!r}")
    return float(value)


def _is_int(value: object) -> bool:
    """Return True for ints and NumPy integers, False for bool and everything else.

    Parameters
    ----------
    value : object
        Value to test.

    Returns
    -------
    bool
    """
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


# --- colors ----------------------------------------------------------------

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB colors to CIELAB, where distances follow perceived color differences.

    Parameters
    ----------
    rgb : np.ndarray
        Any shape ending in 3, values 0 to 255.

    Returns
    -------
    np.ndarray
        float32, same shape. L is 0 to 100; a and b are about -128 to 127.

    Example
    -------
    >>> rgb_to_lab(np.array([255, 255, 255])).round(1)
    array([100.,   0.,   0.], dtype=float32)
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    lab = cv2.cvtColor(rgb.reshape(-1, 1, 3) / 255, cv2.COLOR_RGB2LAB)
    return lab.reshape(rgb.shape)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB colors back to RGB.

    Parameters
    ----------
    lab : np.ndarray
        Any shape ending in 3.

    Returns
    -------
    np.ndarray
        float32, same shape, values clipped to 0 to 255.
    """
    lab = np.asarray(lab, dtype=np.float32)
    rgb = cv2.cvtColor(lab.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(lab.shape)
    return np.clip(rgb * 255, 0, 255)


# --- nearest-color search (Strategy pattern) -------------------------------

class NearestColor:
    """Finds the closest reference color for many query colors.

    A matcher is built once for a fixed set of points, for example the
    CIELAB colors of all tiles, and then queried for every new image.
    Subclasses only implement ``_nearest`` (Template Method). The base class
    merges duplicate points first, keeping the lowest index, so tiles with
    exactly the same color are chosen as by ``argmin`` in Lab 1. Distinct
    points at (almost) the same distance may still resolve differently,
    because each method rounds distances in its own way.

    Parameters
    ----------
    points : np.ndarray
        Reference colors, shape (P, 3).
    """

    name = "base"

    def __init__(self, points: np.ndarray) -> None:
        """Store the distinct reference colors as float32 (shape (P, 3), P >= 1)."""
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise InvalidInputError(
                f"points must have shape (P, 3) with P >= 1, got {points.shape}")
        unique, first = np.unique(points, axis=0, return_index=True)
        order = np.argsort(first)
        self.points = unique[order]          # distinct colors, in their original order
        self._index = first[order]           # distinct color -> lowest original index

    def query(self, colors: np.ndarray) -> np.ndarray:
        """Index of the closest point for every color.

        Parameters
        ----------
        colors : np.ndarray
            Query colors, shape (N, 3).

        Returns
        -------
        np.ndarray
            int, shape (N,), indices into the original ``points``.
        """
        return self._index[self._nearest(np.asarray(colors, dtype=np.float32).reshape(-1, 3))]

    def _nearest(self, colors: np.ndarray) -> np.ndarray:
        """Index into ``self.points`` of the closest point for every color.

        Parameters
        ----------
        colors : np.ndarray
            float32, shape (N, 3).

        Returns
        -------
        np.ndarray
            int, shape (N,).
        """
        raise NotImplementedError


class BroadcastMatcher(NearestColor):
    """Lab 1 method: one (N, P, 3) difference tensor, then argmin.

    Time and memory grow with N x P: 4096 cells and 592 tiles make a
    29 MB temporary array.
    """

    name = "broadcast"

    def _nearest(self, colors: np.ndarray) -> np.ndarray:
        """Closest point for every color, from all N x P differences at once.

        Parameters
        ----------
        colors : np.ndarray
            float32, shape (N, 3).

        Returns
        -------
        np.ndarray
            int, shape (N,): indices into ``self.points``.
        """
        diff = colors[:, None, :] - self.points[None, :, :]
        return (diff * diff).sum(axis=2).argmin(axis=1)


class MatmulMatcher(NearestColor):
    """Squared distances from one matrix product.

    ``|c - p|^2 = |c|^2 - 2 c.p + |p|^2``. The ``|c|^2`` term is the same
    for every point, so the argmin only needs ``|p|^2 - 2 c.p``: an (N, P)
    matrix instead of an (N, P, 3) tensor. In float32 this form loses some
    precision to cancellation, so very near ties can flip.
    """

    name = "matmul"

    def __init__(self, points: np.ndarray) -> None:
        """Precompute ``-2 p`` and ``|p|^2`` once.

        Parameters
        ----------
        points : np.ndarray
            Reference colors, shape (P, 3).
        """
        super().__init__(points)
        self._minus_2pt = -2 * self.points.T
        self._p_sq = (self.points * self.points).sum(axis=1)

    def _nearest(self, colors: np.ndarray) -> np.ndarray:
        """Closest point for every color, from one (N, P) matrix product.

        Parameters
        ----------
        colors : np.ndarray
            float32, shape (N, 3).

        Returns
        -------
        np.ndarray
            int, shape (N,): indices into ``self.points``.
        """
        scores = colors @ self._minus_2pt
        scores += self._p_sq
        return scores.argmin(axis=1)


class KDTreeMatcher(NearestColor):
    """k-d tree search with ``scipy.spatial.cKDTree``.

    The tree is built once (O(P log P)); each query then takes about
    O(log P) instead of O(P). Large queries run on several threads; small
    ones stay on one, where thread start-up would cost more than it saves.
    Distances are compared in float64 (Lab 1 used float32), so in rare near
    ties the tree can pick another, equally close tile.
    """

    name = "kdtree"
    _workers = max(1, min(config.QUERY_WORKERS, os.cpu_count() or 1))

    def __init__(self, points: np.ndarray) -> None:
        """Build the k-d tree once.

        Parameters
        ----------
        points : np.ndarray
            Reference colors, shape (P, 3).
        """
        super().__init__(points)
        self._tree = cKDTree(self.points)

    def _nearest(self, colors: np.ndarray) -> np.ndarray:
        """Closest point for every color, from a k-d tree query.

        Parameters
        ----------
        colors : np.ndarray
            float32, shape (N, 3).

        Returns
        -------
        np.ndarray
            int, shape (N,): indices into ``self.points``.
        """
        workers = self._workers if len(colors) >= config.PARALLEL_QUERY_MIN else 1
        return self._tree.query(colors, k=1, workers=workers)[1]


MATCHERS: dict[str, type[NearestColor]] = {
    cls.name: cls for cls in (KDTreeMatcher, MatmulMatcher, BroadcastMatcher)}


def make_matcher(points: np.ndarray, method: str = config.DEFAULT_MATCHER) -> NearestColor:
    """Build a nearest-color matcher.

    Parameters
    ----------
    points : np.ndarray
        Reference colors, shape (P, 3).
    method : str
        ``"kdtree"`` (default), ``"matmul"`` or ``"broadcast"``.

    Returns
    -------
    NearestColor
        Ready to ``query``.

    Raises
    ------
    InvalidInputError
        If the method name is unknown or ``points`` has the wrong shape.

    Example
    -------
    >>> m = make_matcher(np.array([[0, 0, 0], [50, 0, 0], [50, 0, 0]]))
    >>> m.query(np.array([[45.0, 1.0, 1.0]])).tolist()   # tie between 1 and 2 -> 1
    [1]
    """
    return check_matcher(method)(points)


def check_matcher(method: str) -> type[NearestColor]:
    """Return the matcher class for a method name.

    Parameters
    ----------
    method : str
        A key of ``MATCHERS``.

    Returns
    -------
    type
        Subclass of ``NearestColor``.

    Raises
    ------
    InvalidInputError
        If the name is unknown.
    """
    try:
        return MATCHERS[method]
    except (KeyError, TypeError):
        raise InvalidInputError(
            f"unknown matcher {method!r}; choose one of {sorted(MATCHERS)}") from None


# --- files -----------------------------------------------------------------

def list_image_files(directory: str | Path,
                     extensions: Iterable[str] = config.TILE_EXTENSIONS) -> list[Path]:
    """List the image files in a folder (not recursive), sorted by name.

    Parameters
    ----------
    directory : str or Path
        Folder to scan.
    extensions : iterable of str
        Accepted lowercase suffixes such as ``".png"``.

    Returns
    -------
    list of Path

    Raises
    ------
    FileNotFoundError
        If the folder does not exist.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"directory not found: {directory}")
    allowed = {e.lower() for e in extensions}
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in allowed)
