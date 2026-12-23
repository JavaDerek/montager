import numpy as np
import pytest

from montager import match


def _solid(rgb, n=32):
    return np.full((n, n, 3), rgb, np.uint8)


def test_features_shapes_and_colour_order():
    c_red, s = match.features(_solid((255, 0, 0)))
    c_blue, _ = match.features(_solid((0, 0, 255)))
    assert c_red.shape == (48,) and s.shape == (64,)
    assert c_red[1] > 0 > c_blue[2]  # red has +a, blue has -b


def test_cost_prefers_matching_colour():
    cells = [match.features(_solid(c)) for c in [(250, 10, 10), (10, 10, 250)]]
    tiles = [match.features(_solid(c)) for c in [(10, 10, 240), (240, 20, 20)]]
    cc, cs = np.stack([f[0] for f in cells]), np.stack([f[1] for f in cells])
    tc, ts = np.stack([f[0] for f in tiles]), np.stack([f[1] for f in tiles])
    cost = match.cost_matrix(cc, cs, tc, ts, np.ones(2, np.float32), 0.5, np.zeros(2, np.float32))
    res = match.assign(cost, 1, np.array([[0, 0], [1, 0]], np.float32), 0)
    assert list(res) == [1, 0]


def test_face_weight_scales_cost():
    cc = np.zeros((2, 48), np.float32); tc = np.ones((1, 48), np.float32) * 10
    s = np.zeros((2, 64), np.float32); ts = np.zeros((1, 64), np.float32)
    cost = match.cost_matrix(cc, s, tc, ts, np.array([1, 4], np.float32), 0, np.zeros(1, np.float32))
    assert cost[1, 0] == pytest.approx(4 * cost[0, 0])


def test_both_bonus_breaks_ties():
    cc = np.zeros((1, 48), np.float32); tc = np.zeros((2, 48), np.float32)
    s = np.zeros((1, 64), np.float32); ts = np.zeros((2, 64), np.float32)
    cost = match.cost_matrix(cc, s, tc, ts, np.ones(1, np.float32), 0, np.array([0, 0.1], np.float32))
    assert match.assign(cost, 1, np.zeros((1, 2), np.float32), 0)[0] == 1


def test_unique_when_enough_tiles():
    rng = np.random.default_rng(0)
    cost = rng.random((20, 30)).astype(np.float32)
    pos = np.array([[i % 5, i // 5] for i in range(20)], np.float32)
    res = match.assign(cost, 1, pos, 0)
    assert len(set(res)) == 20


def test_reuse_limit_and_min_distance():
    rng = np.random.default_rng(1)
    cost = rng.random((36, 16)).astype(np.float32)   # 48 slots for 36 cells: some slack
    pos = np.array([[i % 6, i // 6] for i in range(36)], np.float32)
    res = match.assign(cost, 3, pos, 2.5)
    assert max(np.bincount(res)) <= 3
    assert match.min_repeat_distance(res, pos) >= 2.5


def test_too_few_tiles_raises():
    with pytest.raises(ValueError):
        match.assign(np.zeros((10, 3), np.float32), 2, np.zeros((10, 2), np.float32), 0)


def test_pins_are_respected():
    rng = np.random.default_rng(2)
    cost = rng.random((9, 9)).astype(np.float32)
    pos = np.array([[i % 3, i // 3] for i in range(9)], np.float32)
    res = match.assign(cost, 1, pos, 0, fixed={4: 7, 0: 2})
    assert res[4] == 7 and res[0] == 2 and len(set(res)) == 9


def test_grid_cells_row_major():
    img = np.arange(4 * 6).reshape(4, 6, 1).repeat(3, 2).astype(np.uint8)
    cells = match.grid_cells(img, 3, 2)
    assert len(cells) == 6 and cells[1][0, 0, 0] == img[0, 2, 0] and cells[3][0, 0, 0] == img[2, 0, 0]


def test_prefers_unique_when_close():
    # tile 0 fits every cell slightly better than tile 1..3, but reuse should not win by a hair
    cost = np.array([[1.0, 1.05, 1.06, 1.07]] * 3, np.float32)
    res = match.assign(cost, 3, np.array([[0, 0], [5, 0], [10, 0]], np.float32), 0)
    assert len(set(res)) == 3
