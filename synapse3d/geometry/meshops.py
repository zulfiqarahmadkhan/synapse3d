"""Mesh algorithms on plain ``(vertices, faces)`` arrays with shared vertices."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ..core.math3d import Array

Faces = NDArray[np.int64]


def edges(faces: Faces) -> tuple[Faces, Faces, Faces]:
    """Unique edges, the edge number of each face corner (edge from corner k to k+1), and faces per edge."""
    half = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    e, index, count = np.unique(half, axis=0, return_inverse=True, return_counts=True)
    return e, index.reshape(-1, 3), count


def face_normals(v: Array, f: Faces) -> tuple[Array, Array]:
    """Unit normals and areas."""
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    length = np.linalg.norm(c, axis=1)
    return c / np.maximum(length, 1e-300)[:, None], length / 2


def vertex_normals(v: Array, f: Faces) -> Array:
    """Area-weighted unit normals per vertex."""
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.column_stack([np.bincount(f.ravel(), np.repeat(c[:, a], 3), len(v)) for a in range(3)])
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-300)[:, None]


def weld(v: Array, f: Faces, tolerance: float = 1e-9) -> tuple[Array, Faces]:
    """Join vertices closer than ``tolerance`` and drop the ones no face uses."""
    parent = connected_components(sp.coo_matrix(
        (np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(v), len(v))), directed=False)[1] if len(
        p := cKDTree(v).query_pairs(tolerance, output_type="ndarray")) else np.arange(len(v))
    f = parent[f]
    first = np.unique(parent, return_index=True)[1]
    used, index = np.unique(f, return_inverse=True)
    return v[first[used]], index.reshape(-1, 3)


def boundary_loops(f: Faces) -> list[list[int]]:
    """Open borders as ordered vertex loops, in the direction that closes them."""
    half = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    present = set(map(tuple, half.tolist()))
    follow: dict[int, list[int]] = {}
    for a, b in sorted(present):
        if (b, a) not in present:
            follow.setdefault(b, []).append(a)
    loops = []
    while follow:
        path = [next(iter(follow))]
        while path[-1] in follow:
            ways = follow[path[-1]]
            step = ways.pop()
            if not ways:
                del follow[path[-1]]
            if step in path:  # holes that touch in one corner become separate loops
                i = path.index(step)
                if len(path) - i > 2:
                    loops.append(path[i:])
                path = path[:i]
            path.append(step)
    return loops


def orient(v: Array, f: Faces) -> Faces:
    """Make neighbouring faces agree on which side is out, then turn each closed part outward."""
    f = f.copy()
    _, index, _ = edges(f)
    order = np.argsort(index.ravel(), kind="stable")
    ids = index.ravel()[order]
    pair = np.flatnonzero(ids[1:] == ids[:-1])
    a, b = order[pair] // 3, order[pair + 1] // 3
    ca, cb = order[pair] % 3, order[pair + 1] % 3
    agree = f[a, ca] != f[b, cb]  # neighbours must walk the shared edge in opposite directions
    links: list[list[tuple[int, bool]]] = [[] for _ in f]
    for i, j, ok in zip(a.tolist(), b.tolist(), agree.tolist(), strict=True):
        links[i].append((j, ok))
        links[j].append((i, ok))
    flip, part = np.zeros(len(f), dtype=bool), np.full(len(f), -1)
    count = 0
    for seed in range(len(f)):
        if part[seed] >= 0:
            continue
        part[seed], stack = count, [seed]
        while stack:
            i = stack.pop()
            for j, ok in links[i]:
                if part[j] < 0:
                    part[j], flip[j] = count, flip[i] ^ (not ok)
                    stack.append(j)
        count += 1
    f[flip] = f[flip][:, ::-1]
    t = v[f] - v.mean(axis=0)
    volume = np.bincount(part, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])), count)
    inward = volume[part] < 0
    f[inward] = f[inward][:, ::-1]
    return f


def repair(v: Array, f: Faces, tolerance: float = 1e-7, fill_holes: bool = True) -> tuple[Array, Faces]:
    """Weld, drop broken and double faces, agree on directions and close holes."""
    size = float(np.ptp(v, axis=0).max()) or 1.0
    v, f = weld(v, f, tolerance * size)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    f = f[np.sort(np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1])]
    f = orient(v, f)
    if fill_holes:
        new_v, new_f = [v], [f]
        n = len(v)
        for loop in boundary_loops(f):
            ring = np.array(loop)
            if len(ring) == 3:
                new_f.append(ring[None])
                continue
            new_v.append(v[ring].mean(axis=0)[None])
            new_f.append(np.column_stack([ring, np.roll(ring, -1), np.full(len(ring), n)]))
            n += 1
        v, f = np.vstack(new_v), orient(np.vstack(new_v), np.vstack(new_f))
    return v, f


def split_parts(v: Array, f: Faces) -> list[tuple[Array, Faces]]:
    """Pieces that are not connected to each other, largest first."""
    e = edges(f)[0]
    label = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v))), directed=False)[1]
    groups = label[f[:, 0]]
    out = []
    for g in np.unique(groups):
        used, index = np.unique(f[groups == g], return_inverse=True)
        out.append((v[used], index.reshape(-1, 3)))
    return sorted(out, key=lambda p: -len(p[1]))


def smooth(v: Array, f: Faces, iterations: int = 10, strength: float = 0.5) -> Array:
    """Taubin smoothing: a shrinking step then a growing step, so the volume stays. Open borders stay put."""
    e, _, count = edges(f)
    n = len(v)
    a = sp.coo_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), shape=(n, n)).tocsr()
    mean = sp.diags(1 / np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1)) @ a
    free = np.ones(n)
    free[e[count == 1].ravel()] = 0
    v = v.copy()
    back = -strength / (1 - 0.1 * strength)
    for _ in range(iterations):
        for k in (strength, back):
            v += (k * free)[:, None] * (mean @ v - v)
    return v


def loop_subdivide(v: Array, f: Faces) -> tuple[Array, Faces]:
    """One round of Loop subdivision: four faces for each one, on a smoother surface."""
    e, index, count = edges(f)
    n = len(v)
    opposite = np.zeros((len(e), 3))
    for k in range(3):
        np.add.at(opposite, index[:, k], v[f[:, (k + 2) % 3]])
    ends = v[e[:, 0]] + v[e[:, 1]]
    border = count == 1
    mid = np.where(border[:, None], ends / 2, ends * 3 / 8 + opposite / np.maximum(count, 1)[:, None] / 4)
    a = sp.coo_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), shape=(n, n)).tocsr()
    degree = np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1)
    beta = np.where(degree == 3, 3 / 16, 3 / (8 * degree))
    old = v * (1 - degree * beta)[:, None] + (a @ v) * beta[:, None]
    be = e[border]
    if len(be):
        side = np.zeros((n, 3))
        np.add.at(side, be[:, 0], v[be[:, 1]])
        np.add.at(side, be[:, 1], v[be[:, 0]])
        on = np.unique(be)
        old[on] = v[on] * 0.75 + side[on] / 8
    return np.vstack([old, mid]), split_faces(f, index, n)


def split_faces(f: Faces, index: Faces, n: int) -> Faces:
    """Replace each face by four, using edge midpoints numbered from ``n``."""
    m = index + n
    return np.vstack([np.column_stack([f[:, 0], m[:, 0], m[:, 2]]), np.column_stack([f[:, 1], m[:, 1], m[:, 0]]),
                      np.column_stack([f[:, 2], m[:, 2], m[:, 1]]), m])


def refine(v: Array, f: Faces, max_edge: float, limit: int = 400_000) -> tuple[Array, Faces]:
    """Split only edges longer than ``max_edge``, without changing the shape or opening cracks."""
    while True:
        e, index, _ = edges(f)
        long = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) > max_edge
        if not long.any() or len(f) > limit:
            return v, f
        number = np.where(long, len(v) + np.cumsum(long) - 1, -1)
        v = np.vstack([v, (v[e[long, 0]] + v[e[long, 1]]) / 2])
        m = number[index]
        cuts = (m >= 0).sum(axis=1)
        out = [f[cuts == 0], split_faces(f[cuts == 3], m[cuts == 3], 0)]
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            one = (cuts == 1) & (m[:, k] >= 0)
            g, h = f[one], m[one]
            out += [np.column_stack([g[:, k], h[:, k], g[:, j]]), np.column_stack([h[:, k], g[:, i], g[:, j]])]
            two = (cuts == 2) & (m[:, k] < 0)  # edge k is short: cut the corner opposite to it
            g, h = f[two], m[two]
            out += [np.column_stack([g[:, j], h[:, j], h[:, i]]), np.column_stack([h[:, j], g[:, k], g[:, i]]),
                    np.column_stack([h[:, j], g[:, i], h[:, i]])]
        f = np.vstack(out)


def simplify(v: Array, f: Faces, target: int) -> tuple[Array, Faces]:
    """Garland-Heckbert simplification: collapse the edges that change the surface least.

    Each round collapses many edges at once, all far enough apart not to touch the same faces.
    """
    normal, area = face_normals(v, f)
    plane = np.column_stack([normal, -np.einsum("ij,ij->i", normal, v[f[:, 0]])])
    k = np.einsum("ij,ik->ijk", plane, plane) * area[:, None, None]
    quadric = np.zeros((len(v), 4, 4))
    for c in range(3):
        np.add.at(quadric, f[:, c], k)
    e, index, count = edges(f)
    rim = (count == 1)[index]
    for c in range(3):  # hold open borders in place with a steep wall
        i, a, b = np.flatnonzero(rim[:, c]), f[rim[:, c], c], f[rim[:, c], (c + 1) % 3]
        w = np.cross(v[b] - v[a], normal[i])
        length = np.maximum(np.linalg.norm(w, axis=1), 1e-300)[:, None]
        wall = np.column_stack([w / length, -np.einsum("ij,ij->i", w / length, v[a])])
        k = np.einsum("ij,ik->ijk", wall, wall) * (length ** 2)[..., None] * 10
        np.add.at(quadric, a, k)
        np.add.at(quadric, b, k)
    share = 0.3
    while len(f) > target:
        e, _, count = edges(f)
        a, b = e.T
        cost, spot = _collapse_cost(quadric[a] + quadric[b], v[a], v[b])
        pick = np.argsort(cost, kind="stable")[:max(50, int(share * len(e)))]
        pick = pick[_can_collapse(v, f, e[pick], count[pick], spot[pick])]
        taken = np.zeros(len(v), dtype=bool)
        groups = []
        for _ in range(6):  # keep adding edges that are the cheapest around and not next to a chosen one
            if not len(pick):
                break
            rank = np.full(len(e), len(e))
            rank[pick] = np.arange(len(pick))
            near = np.full(len(v), len(e))
            np.minimum.at(near, a[pick], rank[pick])
            np.minimum.at(near, b[pick], rank[pick])
            wide = near.copy()
            np.minimum.at(wide, a, near[b])
            np.minimum.at(wide, b, near[a])
            new = pick[rank[pick] <= np.minimum(wide[a[pick]], wide[b[pick]])]
            groups.append(new)
            ends = np.zeros(len(v), dtype=bool)
            ends[e[new].ravel()] = True
            taken |= ends
            taken[a[ends[b]]] = taken[b[ends[a]]] = True
            pick = pick[~taken[a[pick]] & ~taken[b[pick]]]
        chosen = np.sort(np.concatenate(groups)) if groups else pick
        chosen = chosen[np.argsort(cost[chosen], kind="stable")]
        if not len(chosen):
            if share >= 1:
                break
            share = 1.0
            continue
        chosen = chosen[:max(1, (len(f) - target + 1) // 2)]
        x, y = a[chosen], b[chosen]
        v = v.copy()
        v[x] = spot[chosen]
        quadric[x] += quadric[y]
        to = np.arange(len(v))
        to[y] = x
        f = to[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        used, idx = np.unique(f, return_inverse=True)
        v, quadric, f = v[used], quadric[used], idx.reshape(-1, 3)
    return v, f


def _collapse_cost(q: Array, a: Array, b: Array) -> tuple[Array, Array]:
    """Error and best position for merging the ends of each edge."""
    m, rhs = q[:, :3, :3], -q[:, :3, 3]
    mid = (a + b) / 2
    trace = np.maximum(np.trace(m, axis1=1, axis2=2), 1e-300)
    good = np.linalg.det(m / trace[:, None, None]) > 1e-7
    best = mid.copy()
    best[good] = np.linalg.solve(m[good], rhs[good][..., None])[..., 0]
    size = np.linalg.norm(a - b, axis=1)
    far = np.linalg.norm(best - mid, axis=1) > 2 * size
    best[far] = mid[far]
    options = np.stack([best, a, b])
    h = np.concatenate([options, np.ones((*options.shape[:2], 1))], axis=2)
    errors = np.einsum("oni,nij,onj->on", h, q, h)
    i = errors.argmin(axis=0)
    r = np.arange(len(a))
    return np.maximum(errors[i, r], 0) + 1e-12 * size ** 2, options[i, r]


def _can_collapse(v: Array, f: Faces, e: Faces, faces_on: Faces, spot: Array) -> NDArray[np.bool_]:
    """Edges that can be merged without pinching the surface or turning a face over."""
    n = len(v)
    pair = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    adj = sp.coo_matrix((np.ones(2 * len(pair)), (pair.ravel(), pair[:, ::-1].ravel())), shape=(n, n)).tocsr()
    adj.data[:] = 1
    common = np.asarray(adj[e[:, 0]].multiply(adj[e[:, 1]]).sum(axis=1)).ravel()
    ok = common == faces_on
    order = np.argsort(f.ravel(), kind="stable")
    around = np.bincount(f.ravel(), minlength=n)
    start = np.concatenate([[0], np.cumsum(around)[:-1]])
    for side in (0, 1):
        x, other = e[:, side], e[:, 1 - side]
        c = around[x]
        row = np.repeat(np.arange(len(e)), c)
        corner = order[np.repeat(start[x] - np.concatenate([[0], np.cumsum(c)[:-1]]), c) + np.arange(c.sum())]
        face, k = corner // 3, corner % 3
        g = f[face]
        keep = ~(g == other[row][:, None]).any(axis=1)
        row, k, g = row[keep], k[keep], g[keep]
        p, q = v[g[np.arange(len(g)), (k + 1) % 3]], v[g[np.arange(len(g)), (k + 2) % 3]]
        old, new = np.cross(p - v[x[row]], q - v[x[row]]), np.cross(p - spot[row], q - spot[row])
        dot = np.einsum("ij,ij->i", old, new)
        turned = dot <= 0.1 * np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1)
        ok &= np.bincount(row, turned, len(e)) == 0
    return ok


def curvature(v: Array, f: Faces) -> tuple[Array, Array]:
    """Mean and Gaussian curvature per vertex. A sphere of radius r gives 1/r and 1/r^2."""
    p = v[f]
    angle, cot = np.zeros((len(f), 3)), np.zeros((len(f), 3))
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        cross = np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-300)
        dot = np.einsum("ij,ij->i", a, b)
        angle[:, k], cot[:, k] = np.arctan2(cross, dot), dot / cross
    area = np.bincount(f.ravel(), np.repeat(face_normals(v, f)[1] / 3, 3), len(v))
    lap = np.zeros((len(v), 3))
    for k in range(3):
        i, j = f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        d = (v[j] - v[i]) * cot[:, k, None] / 2
        np.add.at(lap, i, d)
        np.add.at(lap, j, -d)
    area = np.maximum(area, 1e-300)
    mean = -np.einsum("ij,ij->i", lap, vertex_normals(v, f)) / area / 2
    return mean, (2 * np.pi - np.bincount(f.ravel(), angle.ravel(), len(v))) / area


def surface_distance(v: Array, f: Faces, sources: Any) -> Array:
    """Shortest walk along edges from the ``sources`` to every vertex."""
    e = edges(f)[0]
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    return dijkstra(sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr(), directed=False,
                    indices=np.atleast_1d(sources), min_only=True)


def sample(v: Array, f: Faces, count: int, seed: int = 0) -> tuple[Array, Array, Faces]:
    """Evenly spread random surface points, their normals and faces."""
    rng = np.random.default_rng(seed)
    normal, area = face_normals(v, f)
    face = rng.choice(len(f), count, p=area / area.sum())
    r = np.sqrt(rng.random(count))[:, None]
    s = rng.random(count)[:, None]
    a, b, c = v[f[face, 0]], v[f[face, 1]], v[f[face, 2]]
    return a * (1 - r) + b * r * (1 - s) + c * r * s, normal[face], face


class MassProperties(NamedTuple):
    """Volume (m3), surface area (m2), centre of mass and inertia matrix for a density of 1."""

    volume: float
    area: float
    center: Array
    inertia: Array


def mass_properties(v: Array, f: Faces) -> MassProperties:
    """Exact integrals over a closed mesh, summed over tetrahedra from the origin."""
    t = v[f]
    six = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    volume = six.sum() / 6
    total = t.sum(axis=1)
    center = (six[:, None] * total).sum(axis=0) / 24 / volume
    second = (np.einsum("i,ij,ik->jk", six, total, total) + np.einsum("i,ikj,ikl->jl", six, t, t)) / 120
    second -= volume * np.outer(center, center)
    return MassProperties(float(volume), float(face_normals(v, f)[1].sum()), center, np.trace(second) * np.eye(3) - second)


def section(v: Array, f: Faces, value: Array, level: float = 0.0) -> list[Array]:
    """Lines on the surface where the per-vertex ``value`` equals ``level``, as polylines."""
    s = value - level
    s = np.where(s == 0, 1e-12 * (np.ptp(value) or 1.0), s)
    up = s[f] > 0
    cut = up.any(axis=1) & ~up.all(axis=1)
    g, u = f[cut], up[cut]
    lone = np.where((u.sum(axis=1) == 1)[:, None], u, ~u).argmax(axis=1)
    r = np.arange(len(g))
    a, b, c = g[r, lone], g[r, (lone + 1) % 3], g[r, (lone + 2) % 3]
    pairs = np.sort(np.vstack([np.column_stack([a, b]), np.column_stack([a, c])]), axis=1)
    e, index = np.unique(pairs, axis=0, return_inverse=True)
    if not len(e):
        return []
    w = (s[e[:, 0]] / (s[e[:, 0]] - s[e[:, 1]]))[:, None]
    points = v[e[:, 0]] * (1 - w) + v[e[:, 1]] * w
    return [points[p] for p in chain(index.reshape(-1)[:len(g)], index.reshape(-1)[len(g):])]


def chain(a: Faces, b: Faces) -> list[list[int]]:
    """Join segments ``a[i]-b[i]`` into polylines; closed ones repeat their first point."""
    link: dict[int, list[int]] = {}
    for x, y in zip(a.tolist(), b.tolist(), strict=True):
        link.setdefault(x, []).append(y)
        link.setdefault(y, []).append(x)
    out = []
    ends = [x for x, n in link.items() if len(n) == 1]
    for start in ends + list(link):
        while link.get(start):
            line, x = [start], start
            while link.get(x):
                y = link[x].pop()
                link[y].remove(x)
                line.append(y)
                x = y
            if len(line) > 1:
                out.append(line)
    return out


def tubes(lines: list[Array], radius: float, sides: int = 8) -> tuple[Array, Faces, Faces, Array]:
    """Round tubes along polylines: vertices, faces, the input point of each vertex (counted over all lines)
    and how far along its line it sits (0..1)."""
    vs, fs, src, along = [], [], [], []
    base = offset = 0
    ang = np.arange(sides) * 2 * np.pi / sides
    j = np.arange(sides)
    j2 = (j + 1) % sides
    for line in lines:
        p = np.asarray(line, dtype=np.float64)
        n = len(p)
        if n < 2:
            offset += n
            continue
        closed = n > 3 and np.allclose(p[0], p[-1])
        t = np.gradient(p, axis=0)
        if closed:
            t[0] = t[-1] = p[1] - p[-2]
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-300)[:, None]
        x = np.cross(t[0], (0, 1, 0) if abs(t[0, 1]) < 0.9 else (1, 0, 0))
        frames = np.empty((n, 3))
        for i in range(n):  # carry the side direction along without twisting
            x = x - t[i] * (x @ t[i])
            length = np.linalg.norm(x)
            x = x / length if length > 1e-9 else np.cross(t[i], (0.6, 0, 0.8))
            frames[i] = x
        y = np.cross(t, frames)
        ring = p[:, None] + radius * (frames[:, None] * np.cos(ang)[None, :, None] + y[:, None] * np.sin(ang)[None, :, None])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        s /= max(s[-1], 1e-300)
        vs += [ring.reshape(-1, 3), p[[0, -1]]]
        src += [np.repeat(np.arange(n), sides) + offset, np.array([0, n - 1]) + offset]
        along += [np.repeat(s, sides), np.array([0.0, 1.0])]
        lo = base + (np.arange(n - 1)[:, None] * sides + j).ravel()
        lo2 = base + (np.arange(n - 1)[:, None] * sides + j2).ravel()
        cap = base + n * sides
        last = base + (n - 1) * sides
        fs += [np.column_stack([lo, lo2, lo2 + sides]), np.column_stack([lo, lo2 + sides, lo + sides]),
               np.column_stack([j2 + base, j + base, np.full(sides, cap)]),
               np.column_stack([j + last, j2 + last, np.full(sides, cap + 1)])]
        base += n * sides + 2
        offset += n
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.vstack(vs), np.vstack(fs), np.concatenate(src), np.concatenate(along)


def copies(v: Array, f: Faces, positions: Array, axes: Array | None = None, scales: Array | None = None) -> tuple[Array, Faces]:
    """One mesh holding a copy of ``(v, f)`` at every position. ``axes`` are 3x3 rotations, ``scales`` per copy."""
    n = len(positions)
    p = np.repeat(v[None], n, axis=0)
    if scales is not None:
        p = p * (scales[:, None, None] if scales.ndim == 1 else scales[:, None])
    if axes is not None:
        p = np.einsum("nij,nkj->nki", axes, p)
    return (p + positions[:, None]).reshape(-1, 3), (f[None] + np.arange(n)[:, None, None] * len(v)).reshape(-1, 3)


def aim(directions: Array) -> Array:
    """Rotations (n x 3 x 3) that turn +Y into each direction."""
    y = directions / np.maximum(np.linalg.norm(directions, axis=1), 1e-300)[:, None]
    helper = np.where((np.abs(y[:, 0]) < 0.9)[:, None], (1.0, 0, 0), (0, 0, 1.0))
    z = np.cross(helper, y)
    z /= np.maximum(np.linalg.norm(z, axis=1), 1e-300)[:, None]
    return np.stack([np.cross(y, z), y, z], axis=2)
