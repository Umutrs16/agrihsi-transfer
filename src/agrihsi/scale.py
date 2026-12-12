"""Spatial aggregation used for the controlled scale experiment."""

from __future__ import annotations

import numpy as np


def crop_to_factor(length: int, factor: int) -> int:
    if factor < 1:
        raise ValueError("factor must be positive")
    return (length // factor) * factor


def block_mean(image: np.ndarray, factor: int) -> np.ndarray:
    """Mean-pool the last two axes by an integer factor.

    image is (..., H, W). Border pixels that do not fill a block are omitted,
    not padded, so every coarse pixel is an average of the same number of
    fine pixels.
    """
    if factor == 1:
        return np.asarray(image)
    array = np.asarray(image)
    height = crop_to_factor(array.shape[-2], factor)
    width = crop_to_factor(array.shape[-1], factor)
    array = array[..., :height, :width]
    new_shape = array.shape[:-2] + (height // factor, factor, width // factor, factor)
    return array.reshape(new_shape).mean(axis=(-3, -1))
