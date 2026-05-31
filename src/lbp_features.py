from pathlib import Path

import numpy as np
from PIL import Image

try:
    from skimage.feature import local_binary_pattern as skimage_lbp
except ImportError:  # pragma: no cover - used only when scikit-image is unavailable.
    skimage_lbp = None


DEFAULT_RADIUS = 1
DEFAULT_N_POINTS = 8
DEFAULT_METHOD = "uniform"
DEFAULT_IMAGE_SIZE = (32, 32)


def load_gray_image(image_path, image_size=DEFAULT_IMAGE_SIZE):
    """
    Load an image as a normalized grayscale numpy array.
    """
    with Image.open(Path(image_path)) as image:
        image = image.convert("L").resize(image_size)
        gray = np.asarray(image, dtype=np.float32)

    return gray / 255.0


def _manual_uniform_lbp(gray):
    """
    Fallback 8-neighbor uniform LBP for environments without scikit-image.
    """
    gray = np.asarray(gray, dtype=np.float32)
    padded = np.pad(gray, pad_width=1, mode="edge")
    center = padded[1:-1, 1:-1]

    neighbors = [
        padded[:-2, :-2],
        padded[:-2, 1:-1],
        padded[:-2, 2:],
        padded[1:-1, 2:],
        padded[2:, 2:],
        padded[2:, 1:-1],
        padded[2:, :-2],
        padded[1:-1, :-2],
    ]

    bits = np.stack([(neighbor >= center).astype(np.uint8) for neighbor in neighbors], axis=0)
    transitions = np.sum(bits != np.roll(bits, shift=-1, axis=0), axis=0)
    ones = np.sum(bits, axis=0)

    return np.where(transitions <= 2, ones, DEFAULT_N_POINTS + 1).astype(np.float32)


def compute_lbp(
    gray,
    radius=DEFAULT_RADIUS,
    n_points=DEFAULT_N_POINTS,
    method=DEFAULT_METHOD,
):
    """
    Compute the LBP code image from a grayscale image.
    """
    gray = np.asarray(gray, dtype=np.float32)

    if gray.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {gray.shape}")

    if skimage_lbp is not None:
        return skimage_lbp(gray, P=n_points, R=radius, method=method).astype(np.float32)

    if radius != 1 or n_points != 8 or method != "uniform":
        raise ImportError(
            "scikit-image is required for LBP settings other than "
            "radius=1, n_points=8, method='uniform'."
        )

    return _manual_uniform_lbp(gray)


def lbp_histogram(lbp_image, n_points=DEFAULT_N_POINTS, method=DEFAULT_METHOD):
    """
    Convert an LBP code image into a normalized histogram feature.
    """
    if method == "uniform":
        n_bins = n_points + 2
        hist_range = (0, n_bins)
    else:
        n_bins = 2**n_points
        hist_range = (0, n_bins)

    hist, _ = np.histogram(
        lbp_image.ravel(),
        bins=n_bins,
        range=hist_range,
        density=False,
    )
    hist = hist.astype(np.float32)
    hist /= hist.sum() + 1e-8

    return hist


def extract_lbp_feature(
    gray,
    radius=DEFAULT_RADIUS,
    n_points=DEFAULT_N_POINTS,
    method=DEFAULT_METHOD,
):
    """
    Extract a normalized LBP histogram feature from a grayscale image.
    """
    lbp_image = compute_lbp(gray, radius=radius, n_points=n_points, method=method)
    return lbp_histogram(lbp_image, n_points=n_points, method=method)


def extract_lbp_feature_from_path(
    image_path,
    image_size=DEFAULT_IMAGE_SIZE,
    radius=DEFAULT_RADIUS,
    n_points=DEFAULT_N_POINTS,
    method=DEFAULT_METHOD,
):
    """
    Load one image path and extract its LBP histogram feature.
    """
    gray = load_gray_image(image_path, image_size=image_size)
    return extract_lbp_feature(gray, radius=radius, n_points=n_points, method=method)
