"""Shared image quality metrics and fast O(1) 64-bit dHash perceptual deduplication."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np


def compute_dhash64(img_bgr: np.ndarray) -> int:
    """Compute a 64-bit difference hash (9x8 grayscale horizontal gradient)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    h = 0
    for bit in bits:
        h = (h << 1) | int(bit)
    return h


def laplacian_variance(img_bgr: np.ndarray) -> float:
    """Return focus/sharpness score via Laplacian variance on grayscale image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class DHashDeduplicator:
    """Exact perceptual deduplicator for 64-bit dHash using 5-chunk pigeonhole indexing."""

    _CHUNKS = ((0, 0x1FFF), (13, 0x1FFF), (26, 0x1FFF), (39, 0x1FFF), (52, 0x0FFF))

    def __init__(self, max_hamming: int = 4) -> None:
        self.max_hamming = max_hamming
        self._buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in self._CHUNKS]

    def seen_or_add(self, dhash: int) -> bool:
        """Return True if a near-duplicate (Hamming <= max_hamming) was already seen; else record."""
        candidates: set[int] = set()
        for idx, (shift, mask) in enumerate(self._CHUNKS):
            key = (dhash >> shift) & mask
            candidates.update(self._buckets[idx].get(key, ()))
        for prev in candidates:
            if (dhash ^ prev).bit_count() <= self.max_hamming:
                return True
        for idx, (shift, mask) in enumerate(self._CHUNKS):
            key = (dhash >> shift) & mask
            self._buckets[idx][key].append(dhash)
        return False
