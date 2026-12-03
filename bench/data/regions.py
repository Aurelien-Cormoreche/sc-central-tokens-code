"""Group cell crops into tile-aligned read regions (one WSI read per region).

A crop of N px for a cell at extraction position (ex, ey) has origin
o = floor(e + 0.5) - N/2, so the centroid lies within half a pixel of the crop centre, i.e. on
the shared corner of the central 2x2 tokens for an even token grid, at the centre of the central
token for an odd one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np


def crop_origins(ex: np.ndarray, ey: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    if n % 2:
        raise ValueError(f"crop size must be even, got {n}")
    ox = np.floor(np.asarray(ex, dtype=np.float64) + 0.5).astype(np.int64) - n // 2
    oy = np.floor(np.asarray(ey, dtype=np.float64) + 0.5).astype(np.int64) - n // 2
    return ox, oy


@dataclass
class Region:
    x0: int
    y0: int
    w: int
    h: int
    cells: np.ndarray      # (k,) indices into the slide's extraction cell list
    dx: np.ndarray         # (k,) crop origin relative to the region
    dy: np.ndarray


def plan_regions(ox: np.ndarray, oy: np.ndarray, n: int, region_px: int) -> List[Region]:
    """Cells bucketed by the region_px tile holding their crop origin; each region is the tight
    bounding box of its cells' crops (<= region_px + n per side). Regions are ordered row-major
    and cells within a region by (dy, dx), so reads sweep the slide once."""
    if len(ox) == 0:
        return []
    tx = np.floor_divide(ox, region_px)
    ty = np.floor_divide(oy, region_px)
    order = np.lexsort((ox, oy, tx, ty))
    keys = np.stack([ty[order], tx[order]], axis=1)
    bounds = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
    regions = []
    for chunk in np.split(order, bounds):
        x0, y0 = int(ox[chunk].min()), int(oy[chunk].min())
        x1, y1 = int(ox[chunk].max()) + n, int(oy[chunk].max()) + n
        regions.append(Region(x0, y0, x1 - x0, y1 - y0, chunk.astype(np.int64),
                              (ox[chunk] - x0).astype(np.int64), (oy[chunk] - y0).astype(np.int64)))
    return regions


def read_crops(read, dx: np.ndarray, dy: np.ndarray, n: int, out: np.ndarray, error=Exception) -> int:
    """Fill `out` (a region's array) at every crop (origins dx, dy in it, n x n) when the region cannot be read
    as a whole: read the bounding box of the crops; when that fails (`error`), split the crops in two along the
    box's longer side and read each half the same way. A corrupt tile inside the region but away from every crop
    (the manifest keeps crops clear of unreadable blocks) is skipped this way; a crop that cannot be read itself
    raises. `read(x, y, w, h)` reads in region coordinates. Returns the number of reads that failed."""
    failed = 0
    stack = [np.arange(len(dx))]
    while stack:
        idx = stack.pop()
        x0, y0 = int(dx[idx].min()), int(dy[idx].min())
        x1, y1 = int(dx[idx].max()) + n, int(dy[idx].max()) + n
        try:
            out[y0:y1, x0:x1] = read(x0, y0, x1 - x0, y1 - y0)
        except error:
            failed += 1
            if len(idx) == 1 or (x1 - x0 == n and y1 - y0 == n):     # one crop (or crops at one origin)
                raise
            key = dx if x1 - x0 >= y1 - y0 else dy
            o = idx[np.argsort(key[idx], kind="stable")]
            stack += [o[: len(o) // 2], o[len(o) // 2:]]
    return failed


FAR = 1 << 62                                # an unbounded box side


def valid_box(scale: float, region=None, remap=None) -> tuple:
    """Extraction-px box [x0, x1) x [y0, y1) a multicell tile may show: the slide's `regions` box, and the rows above
    a `remap` copy. The image edge is not included (the reader pads beyond it). Single-cell crops never need this:
    the manifest keeps them clear of these edges, but a tile reaches past the cells it embeds."""
    x0, y0, x1, y1 = 0, 0, FAR, FAR
    if region is not None:
        if region.x_min is not None:
            x0 = max(x0, int(math.ceil(region.x_min * scale)))
        if region.y_min is not None:
            y0 = max(y0, int(math.ceil(region.y_min * scale)))
        if region.x_max is not None:
            x1 = min(x1, int(math.floor(region.x_max * scale)))
        if region.y_max is not None:
            y1 = min(y1, int(math.floor(region.y_max * scale)))
    if remap is not None:
        y1 = min(y1, int(math.floor(remap.from_row * scale)))
    return x0, y0, x1, y1


def read_tile(read, x0: int, y0: int, t: int, valid: tuple, error=Exception, min_px: int = 64) -> tuple:
    """A t x t tile at (x0, y0), white (255) outside `valid` (valid_box) and wherever the slide cannot be read.

    `read(x, y, w, h)` reads an extraction-px box (padding beyond the image). A box that fails (`error`) is split in
    two along its longer side and each half read the same way, down to min_px: only the unreadable parts (a corrupt
    tile near the cells; the manifest keeps the cells' own crops clear of them) turn white.
    Returns (array (t, t, 3) uint8, number of pixels left white because they could not be read)."""
    out = np.full((t, t, 3), 255, dtype=np.uint8)
    vx0, vy0, vx1, vy1 = valid
    bx0, by0, bx1, by1 = max(x0, vx0), max(y0, vy0), min(x0 + t, vx1), min(y0 + t, vy1)
    stack = [(bx0, by0, bx1, by1)] if bx1 > bx0 and by1 > by0 else []
    bad = 0
    while stack:
        a, b, c, d = stack.pop()
        try:
            out[b - y0:d - y0, a - x0:c - x0] = read(a, b, c - a, d - b)
        except error:
            if max(c - a, d - b) <= min_px:
                bad += (c - a) * (d - b)
            elif c - a >= d - b:
                m = (a + c) // 2
                stack += [(a, b, m, d), (m, b, c, d)]
            else:
                m = (b + d) // 2
                stack += [(a, b, c, m), (a, m, c, d)]
    return out, bad


def emission_order(regions: List[Region]) -> np.ndarray:
    """Cell indices in the order the extractor emits them (= row order of the output h5)."""
    if not regions:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([r.cells for r in regions])
