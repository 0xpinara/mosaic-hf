"""Similarity metrics between two images of the same shape: MSE and SSIM."""

from __future__ import annotations

import cv2
import numpy as np

from . import config
from .utils import InvalidInputError


def _check_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Check that two arrays are images of the same shape.

    Parameters
    ----------
    a, b : np.ndarray
        Shape (H, W) or (H, W, C).

    Returns
    -------
    tuple of np.ndarray

    Raises
    ------
    InvalidInputError
        If the shapes differ, or the arrays are empty or not 2-D/3-D.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise InvalidInputError(f"images must have the same shape, got {a.shape} and {b.shape}")
    if a.ndim not in (2, 3) or a.size == 0:
        raise InvalidInputError(f"expected non-empty 2-D or 3-D images, got shape {a.shape}")
    return a, b


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error over all pixels and channels (lower is better).

    For uint8 images ``cv2.norm`` sums the squared differences in one pass
    without making float copies of the images.

    Parameters
    ----------
    a, b : np.ndarray
        Images of the same shape, values 0..255.

    Returns
    -------
    float

    Example
    -------
    >>> mse(np.zeros((2, 2, 3), np.uint8), np.full((2, 2, 3), 2, np.uint8))
    4.0
    """
    a, b = _check_pair(a, b)
    fast = a.dtype == b.dtype == np.uint8 and (a.ndim == 2 or a.shape[2] <= 4)
    if fast:
        return float(cv2.norm(a, b, cv2.NORM_L2SQR)) / a.size
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = config.DATA_RANGE,
         win_size: int = config.SSIM_WINDOW) -> float:
    """Mean structural similarity, averaged over the channels (1 = identical).

    Same formula as
    ``skimage.metrics.structural_similarity(a, b, channel_axis=2, data_range=255)``
    with its defaults: a win_size x win_size uniform window, sample
    covariance, K1 = 0.01, K2 = 0.03, and a border of ``win_size // 2`` px
    left out of the mean. The local means and (co)variances come from
    OpenCV box filters on float32, about 6x faster than scikit-image's
    float64 filters. Each image is first shifted by its own mean, which
    keeps the numbers small and the float32 result within about 1e-6 of
    scikit-image. The border is excluded, so the border mode does not
    change the result.

    Parameters
    ----------
    a, b : np.ndarray
        Images of the same shape (H, W) or (H, W, C), both sides >= win_size.
    data_range : float
        Value range of the pixels (255 for uint8).
    win_size : int
        Odd window side.

    Returns
    -------
    float

    Raises
    ------
    InvalidInputError
        If the images are smaller than the window or the window is not odd.
    """
    a, b = _check_pair(a, b)
    if win_size < 3 or win_size % 2 == 0:
        raise InvalidInputError(f"win_size must be odd and >= 3, got {win_size}")
    if min(a.shape[:2]) < win_size:
        raise InvalidInputError(f"images of shape {a.shape} are smaller than the "
                                f"{win_size}x{win_size} SSIM window")
    if a.ndim == 3 and a.shape[2] > 4:
        raise InvalidInputError(f"at most 4 channels are supported, got {a.shape[2]}")
    a, shift_a = _centered(a)    # (co)variances do not change with a shift, and smaller
    b, shift_b = _centered(b)    # numbers lose less precision in box(a*a) - mu*mu

    def box(x: np.ndarray) -> np.ndarray:
        """Local mean over the window.

        Parameters
        ----------
        x : np.ndarray
            float32 image, shape (H, W) or (H, W, C).

        Returns
        -------
        np.ndarray
            Same shape and dtype.
        """
        return cv2.blur(x, (win_size, win_size), borderType=cv2.BORDER_REFLECT)

    n = win_size * win_size
    cov_norm = n / (n - 1)                                  # sample covariance
    c1 = (config.SSIM_K1 * data_range) ** 2
    c2 = (config.SSIM_K2 * data_range) ** 2

    mu_a, mu_b = box(a), box(b)                              # local means of the shifted images
    var_sum = cov_norm * (box(a * a) + box(b * b) - mu_a * mu_a - mu_b * mu_b)   # var_a + var_b
    cov_ab = cov_norm * (box(a * b) - mu_a * mu_b)
    mu_a = cv2.add(mu_a, shift_a)                            # back to the real local means
    mu_b = cv2.add(mu_b, shift_b)
    mu_ab = mu_a * mu_b
    mu_sq = mu_a * mu_a + mu_b * mu_b                        # mu_a^2 + mu_b^2
    s_map = ((2 * mu_ab + c1) * (2 * cov_ab + c2)) / ((mu_sq + c1) * (var_sum + c2))

    pad = win_size // 2
    return float(s_map[pad:-pad, pad:-pad].mean(dtype=np.float64))


def _centered(x: np.ndarray) -> tuple[np.ndarray, tuple[float, ...]]:
    """An image as float32 minus its mean color, in one OpenCV pass.

    Parameters
    ----------
    x : np.ndarray
        Shape (H, W) or (H, W, C) with C <= 4.

    Returns
    -------
    centered : np.ndarray
        float32, same shape.
    shift : tuple of float
        The mean of every channel (OpenCV scalar), to add back later.
    """
    shift = cv2.mean(x)
    return cv2.subtract(np.ascontiguousarray(x), shift, dtype=cv2.CV_32F), shift


def ssim_reference(a: np.ndarray, b: np.ndarray, data_range: float = config.DATA_RANGE) -> float:
    """SSIM from scikit-image, used to check ``ssim`` (the Lab 1 metric).

    Parameters
    ----------
    a, b : np.ndarray
        Images of the same shape (H, W) or (H, W, C).
    data_range : float
        Value range of the pixels.

    Returns
    -------
    float
    """
    from skimage.metrics import structural_similarity  # slow import, only needed here

    a, b = _check_pair(a, b)
    return float(structural_similarity(a, b, channel_axis=2 if a.ndim == 3 else None,
                                       data_range=data_range))


def similarity(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """MSE and SSIM between two images.

    Parameters
    ----------
    a, b : np.ndarray
        Images of the same shape, values 0..255.

    Returns
    -------
    dict of str to float
        ``{"mse": ..., "ssim": ...}``.
    """
    return {"mse": mse(a, b), "ssim": ssim(a, b)}
