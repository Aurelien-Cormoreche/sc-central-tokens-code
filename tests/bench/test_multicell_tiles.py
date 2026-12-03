"""Stage-2b tiles: white outside the slide's usable box (regions, remap copy) and where the slide cannot be read."""
import numpy as np
import pytest

from bench.config import Region, Remap
from bench.data.regions import FAR, read_tile, valid_box


class Bad(Exception):
    pass


def _image(h=300, w=400):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)          # never 255: white = filled by read_tile


def _reader(img, corrupt=None, calls=None):
    """read(x, y, w, h) over `img`, padding 255 beyond it; raises Bad when the box touches `corrupt` (x0, y0, x1, y1)."""
    def read(x, y, w, h):
        if calls is not None:
            calls.append((x, y, w, h))
        if corrupt is not None:
            cx0, cy0, cx1, cy1 = corrupt
            if x < cx1 and x + w > cx0 and y < cy1 and y + h > cy0:
                raise Bad(f"({x},{y},{w},{h})")
        out = np.full((h, w, 3), 255, dtype=np.uint8)
        H, W = img.shape[:2]
        a, b, c, d = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if c > a and d > b:
            out[b - y:d - y, a - x:c - x] = img[b:d, a:c]
        return out
    return read


def test_valid_box():
    assert valid_box(1.0) == (0, 0, FAR, FAR)
    assert valid_box(1.0, Region(y_max=19038)) == (0, 0, FAR, 19038)
    assert valid_box(0.5, Region(x_min=101, y_min=10, x_max=300)) == (51, 5, 150, FAR)
    assert valid_box(1.0, None, Remap(from_row=21024, dy=19808, dx=12757)) == (0, 0, FAR, 21024)
    assert valid_box(1.0, Region(y_max=30000), Remap(from_row=21024, dy=19808, dx=12757))[3] == 21024


def test_read_tile_inside_is_the_image():
    img = _image()
    t, bad = read_tile(_reader(img), 50, 40, 64, valid_box(1.0), Bad)
    assert bad == 0 and np.array_equal(t, img[40:104, 50:114])


def test_read_tile_is_white_outside_the_valid_box_and_the_image():
    img = _image()
    # the box's lower edge at row 100 (a cut, or a remap copy from row 100): the rows below are not read
    calls = []
    t, bad = read_tile(_reader(img, calls=calls), 50, 60, 64, (0, 0, FAR, 100), Bad)
    assert bad == 0
    assert np.array_equal(t[:40], img[60:100, 50:114]) and (t[40:] == 255).all()
    assert all(y + h <= 100 for _, y, _, h in calls)
    # beyond the image (left and top): white, the rest is the image
    t, _ = read_tile(_reader(img), -10, -20, 64, valid_box(1.0), Bad)
    assert (t[:20] == 255).all() and (t[:, :10] == 255).all() and np.array_equal(t[20:, 10:], img[:44, :54])
    # nothing valid: all white, nothing read
    calls = []
    t, bad = read_tile(_reader(img, calls=calls), 0, 200, 64, (0, 0, FAR, 150), Bad)
    assert (t == 255).all() and bad == 0 and calls == []


def test_read_tile_reads_around_an_unreadable_part():
    img = _image(600, 600)
    corrupt = (300, 300, 340, 340)                     # a corrupt block inside the tile's lower-right quarter
    t, bad = read_tile(_reader(img, corrupt), 100, 100, 256, valid_box(1.0), Bad, min_px=16)
    white = (t == 255).all(-1)
    # the corrupt block is white; at most a min_px-wide rim around it is lost too; the rest is the image
    assert white[200:240, 200:240].all()
    assert not white[:184, :].any() and not white[:, :184].any()
    assert bad == int(white.sum()) and 40 * 40 <= bad <= 72 * 72
    ok = ~white
    assert np.array_equal(t[ok], img[100:356, 100:356][ok])


def test_read_tile_all_unreadable_is_white_not_an_error():
    img = _image()
    t, bad = read_tile(_reader(img, (0, 0, 10_000, 10_000)), 10, 10, 128, valid_box(1.0), Bad, min_px=64)
    assert (t == 255).all() and bad == 128 * 128


def test_read_tile_other_errors_propagate():
    def read(x, y, w, h):
        raise KeyError("not a read error")
    with pytest.raises(KeyError):
        read_tile(read, 0, 0, 32, valid_box(1.0), Bad)
