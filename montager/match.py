"""Pure matching and layout logic (unit tested): features, cost matrix, assignment with reuse limits."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> float32 CIELAB (L 0..100, a/b roughly -128..127)."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def features(rgb: np.ndarray, sub: int = 4, struct: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Colour signature (sub x sub mean Lab, flattened) and structure signature
    (struct x struct L, zero-mean, unit-norm) of one square patch."""
    L = lab(rgb)
    colour = cv2.resize(L, (sub, sub), interpolation=cv2.INTER_AREA).reshape(-1)
    s = cv2.resize(L[..., 0], (struct, struct), interpolation=cv2.INTER_AREA).reshape(-1)
    s = s - s.mean()
    s = s / (np.linalg.norm(s) + 1e-6)
    return colour.astype(np.float32), s.astype(np.float32)


def grid_cells(img: np.ndarray, cols: int, rows: int) -> list[np.ndarray]:
    """Split an image whose size is an exact multiple of (cols, rows) into row-major cells."""
    h, w = img.shape[:2]
    ch, cw = h // rows, w // cols
    return [img[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] for r in range(rows) for c in range(cols)]


def cost_matrix(cell_col, cell_str, tile_col, tile_str, cell_w, struct_w, tile_bonus) -> np.ndarray:
    """cells x tiles cost. Colour: mean Lab distance per sub-cell. Structure: 1 - correlation of L.
    cell_w scales each cell's cost (face areas matter more); tile_bonus is subtracted per tile."""
    n_sub = cell_col.shape[1] // 3
    cc = cell_col.reshape(len(cell_col), n_sub, 3)
    tc = tile_col.reshape(len(tile_col), n_sub, 3)
    # mean over sub-cells of Euclidean Lab distance, computed sub-cell by sub-cell to bound memory
    colour = np.zeros((len(cc), len(tc)), np.float32)
    for k in range(n_sub):
        d = cc[:, None, k, :] - tc[None, :, k, :]
        colour += np.sqrt((d * d).sum(-1))
    colour /= n_sub
    structure = 1.0 - cell_str @ tile_str.T  # 0 (same) .. 2 (inverted)
    c = colour + struct_w * structure * 25.0  # 25 ~ one "Lab unit" scale for correlation
    c *= cell_w[:, None]
    c -= tile_bonus[None, :]
    return c


def assign(cost: np.ndarray, max_uses: int, positions: np.ndarray, min_dist: float,
           fixed: dict[int, int] | None = None, max_rounds: int = 50,
           reuse_cost: float = 0.25) -> np.ndarray:
    """Optimal cell->tile assignment, then local repair of repeats that sit too close.

    Each tile is used at most max_uses times (later copies of a tile cost slightly more, so
    unique use wins when matches are close). Any two uses of a tile end at least min_dist apart
    (in cells) where possible. Each extra use of a tile adds reuse_cost x median cost, so a
    repeat only wins over a fresh tile when it matches clearly better. A too-close cell either swaps tiles with another cell or moves to
    a tile with spare uses, whichever raises the total cost least. fixed maps cell -> tile."""
    n_cells, n_tiles = cost.shape
    fixed = dict(fixed or {})
    if n_tiles * max_uses < n_cells:
        raise ValueError(f"{n_tiles} tiles x {max_uses} uses < {n_cells} cells; allow more reuse or a coarser grid")
    free_cells = np.array([i for i in range(n_cells) if i not in fixed])
    uses_left = np.full(n_tiles, max_uses)
    for c, t in fixed.items():
        uses_left[t] -= 1
    if (uses_left < 0).any():
        raise ValueError("a pinned tile is pinned more times than max_uses allows")
    copies = [(t, k) for t in range(n_tiles) for k in range(uses_left[t])]
    col_tile = np.array([t for t, _ in copies])
    col_rank = np.array([k for _, k in copies])
    base = cost[free_cells][:, col_tile] + col_rank[None, :] * (np.median(np.abs(cost)) * reuse_cost + 1e-3)
    result = np.empty(n_cells, dtype=int)
    for c, t in fixed.items():
        result[c] = t
    r, cidx = linear_sum_assignment(base)
    result[free_cells[r]] = col_tile[cidx]
    if min_dist > 0:
        _repair(result, cost, positions, min_dist, set(fixed), max_uses, max_rounds)
    return result


def _ok_at(tile, cell, result, positions, min_dist, ignore=()):
    """True if placing tile at cell keeps it min_dist from its other uses (cells in ignore skipped)."""
    others = np.nonzero(result == tile)[0]
    others = [o for o in others if o != cell and o not in ignore]
    if not others:
        return True
    return bool(np.min(np.linalg.norm(positions[others] - positions[cell], axis=1)) >= min_dist)


def _repair(result, cost, positions, min_dist, pinned, max_uses, max_rounds):
    n_cells, n_tiles = cost.shape
    for _ in range(max_rounds):
        bad = _too_close(result, positions, min_dist, pinned)
        if not bad:
            return
        for v, t in bad:
            if result[v] != t or _ok_at(t, v, result, positions, min_dist):
                continue  # already fixed by an earlier move
            cur = cost[v, t]
            best, move = np.inf, None
            # option 1: a tile with spare uses that fits here
            counts = np.bincount(result, minlength=n_tiles)
            for u in np.argsort(cost[v])[:200]:
                if u != t and counts[u] < max_uses and _ok_at(u, v, result, positions, min_dist):
                    d = cost[v, u] - cur
                    if d < best:
                        best, move = d, ("use", int(u))
                    break
            # option 2: swap with another free cell j
            for j in np.argsort(cost[:, t])[:400]:  # cells that suit tile t best
                j = int(j)
                if j == v or j in pinned:
                    continue
                tj = result[j]
                if tj == t:
                    continue
                d = cost[v, tj] + cost[j, t] - cur - cost[j, tj]
                if d < best and _ok_at(t, j, result, positions, min_dist, ignore=(v,)) \
                        and _ok_at(tj, v, result, positions, min_dist, ignore=(j,)):
                    best, move = d, ("swap", j)
            if move is None:
                continue
            if move[0] == "use":
                result[v] = move[1]
            else:
                j = move[1]
                result[v], result[j] = result[j], t
    import warnings
    left = _too_close(result, positions, min_dist, pinned)
    if left:
        warnings.warn(f"could not keep every repeat {min_dist} cells apart; {len(left)} pairs closer")


def _too_close(result, positions, min_dist, pinned):
    """(cell, tile) pairs where a non-pinned cell repeats a tile within min_dist of another use."""
    bad = []
    by_tile: dict[int, list[int]] = {}
    for cell, t in enumerate(result):
        by_tile.setdefault(int(t), []).append(cell)
    for t, cells in by_tile.items():
        if len(cells) < 2:
            continue
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                a, b = cells[i], cells[j]
                if np.linalg.norm(positions[a] - positions[b]) < min_dist:
                    victim = b if b not in pinned else a
                    if victim not in pinned:
                        bad.append((victim, t))
    return bad


def min_repeat_distance(result: np.ndarray, positions: np.ndarray) -> float:
    best = math.inf
    by_tile: dict[int, list[int]] = {}
    for cell, t in enumerate(result):
        by_tile.setdefault(int(t), []).append(cell)
    for cells in by_tile.values():
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                best = min(best, float(np.linalg.norm(positions[cells[i]] - positions[cells[j]])))
    return best
