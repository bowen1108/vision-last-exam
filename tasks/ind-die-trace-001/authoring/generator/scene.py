"""Plan motion at 75 Hz, track ordered stacks and render at 25 Hz."""

from itertools import combinations

import numpy as np
import rig as r
from PIL import Image

NEED, NEED_TWO, CAP = 6, 10, 6


def ticks(seconds):
    return int(round(seconds / r.DT))


# ---------- odd events ----------
def leg(p0, p1, t):
    s = t * t * (3 - 2 * t)
    return p0 + (p1 - p0) * np.asarray(s)[..., None]


def fly_at(e, j):
    u = np.clip((j - e["s"]) / e["m"], 0, 1)
    p = r.well(e["a"]) + (r.well(e["b"]) - r.well(e["a"])) * u
    return (p[0], p[1], 4 * 28 * u * (1 - u), np.pi / 2 * u)


PEN = np.array([0.40, 0.18, 0.08, 0.18, 0.32, 0.18, 0.08, 0.18, 0.40])


def pen_at(e, j):
    """Tip of the hand tool: in, down, grip, up, across, down, let go, up, out."""
    a, b = r.well(e["a"]), r.well(e["b"])
    off = np.array([10.0, -95.0])
    c = np.r_[0, np.cumsum(PEN)] / PEN.sum() * e["m"]
    t = j - e["s"]
    i = int(np.clip(np.searchsorted(c, t, "right") - 1, 0, 8))
    u = float(np.clip((t - c[i]) / (c[i + 1] - c[i]), 0, 1))
    s = u * u * (3 - 2 * u)
    hi, lo = 25.0, r.DOWN
    xy = [a + off * (1 - s), a, a, a, a + (b - a) * s, b, b, b, b + off * s][i]
    z = [
        hi,
        hi + (lo - hi) * u,
        lo,
        lo + (hi - lo) * u,
        hi,
        hi + (lo - hi) * u,
        lo,
        lo + (hi - lo) * u,
        hi,
    ][i]
    return (xy[0], xy[1], z, 2 < i < 7 or (i == 2 and u > 0.5))


def points(e, j):
    if e["kind"] == "turn":
        th = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        c = r.centre(e["g"])
        return np.concatenate(
            [np.stack([c[0] + q * np.cos(th), c[1] + q * np.sin(th), 0 * th], -1) for q in (15, 32)]
        )
    if e["kind"] == "fly":
        x, y, z, a = fly_at(e, j)
        return r.square(x, y, z, a)
    x, y, z, _ = pen_at(e, j)
    z = max(z, 0)
    u = np.linspace(0, 0.3, 5)[:, None]
    return np.concatenate([r.square(x, y, z, 0), [x, y, z] + u * [8, -120, 90]])


def wells_of(e):
    return (
        [i for i in range(r.N) if r.table_of(i) == e["g"]]
        if e["kind"] == "turn"
        else [e["a"], e["b"]]
    )


def pick_events(rng, kinds, seconds):
    out = []
    for kind in kinds:
        for _ in range(500):
            m = ticks(rng.uniform(0.28, 0.34)) if kind != "pen" else ticks(rng.uniform(1.9, 2.1))
            t = rng.uniform(26, seconds - 8)
            if any(abs(t - e["s"] * r.DT) < 6 for e in out):
                continue
            e = dict(kind=kind, s=ticks(t), m=m)
            if kind == "turn":
                e.update(g=int(rng.integers(6)), q=int(rng.choice([1, -1, 2])))
            else:
                a, b = (int(q) for q in rng.choice(12 if kind == "pen" else r.N, 2, replace=False))
                d = np.linalg.norm(r.well(a) - r.well(b))
                if not (25 < d < (110 if kind == "pen" else 45)):
                    continue
                e.update(a=a, b=b)
            out.append(e)
            break
        else:
            return None
    return sorted(out, key=lambda e: e["s"])


# ---------- head paths ----------
def clash(a, b):
    return np.any((a[:, 0] - b[:, 0] > -34) & (np.abs(a[:, 1] - b[:, 1]) < 33))


def plan(rng, seconds, events):
    """Move the next free head. Keep a trial route only if both heads still fit."""
    n = ticks(seconds + 25)
    pos = [np.repeat(r.HOME[k][None], n, 0).copy() for k in (0, 1)]
    z = [np.full(n, r.UP), np.full(n, r.UP)]
    end = [ticks(0.6), ticks(1.0)]
    dips = [[], []]
    last = ticks(seconds)
    waits = 0

    def fits(k, s, path, zz, w):
        tail = ticks(1.0)
        xy = np.concatenate([path, np.repeat(path[-1:], tail, 0)])
        zt = np.concatenate([zz, np.full(tail, r.UP)])
        o = 1 - k
        if s + len(xy) >= n or clash(
            *(
                (xy[: len(path)], pos[1][s : s + len(path)])
                if k == 0
                else (pos[0][s : s + len(path)], xy[: len(path)])
            )
        ):
            return False
        for e in events:
            a, b = max(s, e["s"] - 25), min(s + len(xy), e["s"] + e["m"] + 25)
            if a >= b:
                continue
            i = np.arange(a, b, 4) - s
            if w in wells_of(e) and np.any(zt[i] < r.UP - 0.5):
                return False
            if e["kind"] == "pen" and np.any(
                xy[i, 1] < max(r.well(e["a"])[1], r.well(e["b"])[1]) + 20
            ):
                return False
            p = np.array([points(e, j + s) for j in i])
            if r.hidden(p, k, xy[i]).mean(1).max() > 0.08:
                return False
        old_z = z[k][s : s + len(xy)].copy()
        keep = pos[k][s:].copy()
        pos[k][s : s + len(path)] = path
        pos[k][s + len(path) :] = path[-1]
        z[k][s : s + len(path)] = zz
        ok = True
        if w is not None and dips[k]:
            ok = shown(k, dips[k][-1]["mid"], s + mid) >= NEED
        for i in range(len(dips[o]) - 1):
            if ok and dips[o][i + 1]["mid"] > s:
                ok = shown(o, dips[o][i]["mid"], dips[o][i + 1]["mid"]) >= NEED
        if not ok:
            pos[k][s:] = keep
            z[k][s : s + len(xy)] = old_z
        return ok

    def shown(k, a, b):
        j = np.arange((a // r.SUB + 1) * r.SUB, b, r.SUB)
        return int(r.edge_seen(k, pos[k][j], z[k][j], pos[1 - k][j]).sum())

    while True:
        free = [k for k in (0, 1) if end[k] < last]
        if not free:
            break
        k = min(free, key=lambda k: end[k])
        s = end[k]
        cur = pos[k][s - 1].copy()
        done = False
        for _ in range(40):
            w = int(rng.integers(r.N))
            tgt = r.well(w)
            d = np.linalg.norm(tgt - cur)
            if d < 1 or (d > 130 and np.abs(cur - r.HOME[k]).sum() > 1):
                continue
            m = ticks(0.30 + d / 190 + rng.uniform(0, 0.12))
            a, b, c = (ticks(r.T_LOWER), ticks(rng.uniform(0.08, 0.2)), ticks(r.T_LOWER))
            mid = m + a + b // 2
            path = np.concatenate(
                [leg(cur, tgt, np.arange(1, m + 1) / m), np.repeat(tgt[None], a + b + c, 0)]
            )
            zz = np.concatenate(
                [
                    np.full(m, r.UP),
                    np.linspace(r.UP, r.DOWN, a),
                    np.full(b, r.DOWN),
                    np.linspace(r.DOWN, r.UP, c),
                ]
            )
            if not fits(k, s, path, zz, w):
                continue
            end[k] = s + len(path)
            done = True
            dips[k].append(
                dict(kind="dip", head="LR"[k], well=w, s0=s + m, s1=s + len(path), mid=s + mid)
            )
            break
        if not done:
            waits += 1
            end[k] = s + ticks(0.12)
            if waits > 260:
                return None
    n = max(end) + ticks(0.4)
    for k in (0, 1):
        for i, d in enumerate(dips[k]):
            d["shown"] = shown(k, d["mid"], dips[k][i + 1]["mid"] if i + 1 < len(dips[k]) else n)
            if d["shown"] < NEED:
                return None
    return [p[:n] for p in pos], [q[:n] for q in z], dips, n


# ---------- bookkeeping ----------
def replay(start, items, skip=()):
    """Replay the stacks with selected events skipped. Return wells, loads and validity."""
    st = [list(q) for q in start]
    hold = dict(L=[], R=[])
    for d in items:
        odd = d.get("odd")
        seen = odd is not None and odd not in skip
        if d["kind"] == "dip":
            h, w = hold[d["head"]], st[d["well"]]
            if d["did"] == "pick":
                m = 2 if seen else 1
                if len(w) < m:
                    return st, hold, False
                h += w[-m:]
                del w[-m:]
            elif d["did"] == "place":
                w += h
                h.clear()
            elif seen:  # only the lower one of two came off
                w.append(h.pop(0))
            if len(w) > CAP:
                return st, hold, False
        elif seen:
            if d["kind"] == "turn":
                old = list(st)
                for i in wells_of(d):
                    st[r.turned(i, d["q"])] = old[i]
            else:
                if not st[d["a"]] or len(st[d["b"]]) >= CAP:
                    return st, hold, False
                st[d["b"]].append(st[d["a"]].pop())
    return st, hold, True


def play(rng, dips, events, double, split, dies):
    # Draw provisional labels here to keep all later random draws in order.
    ids = list(map(int, rng.choice(np.arange(1000, 10000), size=dies, replace=False)))
    start = [ids[i :: r.N] for i in range(r.N)]
    items = sorted(dips[0] + dips[1] + events, key=lambda d: d["mid"])
    st = [list(q) for q in start]
    hold = dict(L=[], R=[])
    odd = 0
    out = []
    want = int(rng.integers(len(items) // 5, len(items) - 14)) if double else None
    two = None
    for i, d in enumerate(items):
        d = dict(d)
        if d["kind"] != "dip":
            d["odd"] = odd = odd + 1
            now = replay(st, [d])
            if not now[2]:
                return None
            st = now[0]
            out.append(d)
            continue
        h, w = hold[d["head"]], st[d["well"]]
        d["in"] = len(h)
        go = rng.random() < 0.72
        if two == d["head"] and d["shown"] < NEED_TWO:
            return None
        if not h and w and go:
            if double and two is None and i >= want and len(w) > 2 and d["shown"] >= NEED_TWO:
                d["odd"] = odd = odd + 1
                two = d["head"]
                d["double"] = True
                h += w[-2:]
                del w[-2:]
            else:
                h.append(w.pop())
            d["did"] = "pick"
        elif h and go and len(w) + len(h) <= CAP:
            if two == d["head"] and split:
                d["odd"] = odd = odd + 1
                d["split"] = True
                d["did"] = "none"
                w.append(h.pop(0))
                two = "over"
            else:
                w += h
                h.clear()
                d["did"] = "place"
                two = "over" if two == d["head"] else two
        else:
            d["did"] = "none"
        d["out"] = len(h)
        out.append(d)
    if double and two != "over" or (split and not any(d.get("split") for d in out)):
        return None
    return start, out, st, hold, odd


def views(items, odd):
    """A missed double pickup also hides the later split of that pair."""
    dbl = [d["odd"] for d in items if d.get("double")]
    spl = [d["odd"] for d in items if d.get("split")]
    for k in range(1, odd + 1):
        for c in combinations(range(1, odd + 1), k):
            if not (dbl and spl and dbl[0] in c and spl[0] not in c):
                yield c


# ---------- film ----------
def held(g):
    h = [np.zeros(g["n"], int), np.zeros(g["n"], int)]
    for d in g["items"]:
        if d["kind"] == "dip":
            h["LR".index(d["head"])][d["mid"] :] = d["out"]
    return h


def instant(j, g, hold, top):
    a = np.zeros(6)
    fl = pen = None
    for e in g["items"]:
        if e["kind"] == "turn":
            t = np.clip((j - e["s"]) / e["m"], 0, 1)
            a[e["g"]] += 90 * e["q"] * t * t * (3 - 2 * t)
        elif e["kind"] in ("fly", "pen") and e["s"] <= j <= e["s"] + e["m"]:
            fl, pen = (fly_at(e, j), pen) if e["kind"] == "fly" else (fl, pen_at(e, j))
    return r.draw(
        r.background(top, a), [(*g["pos"][k][j], g["z"][k][j], hold[k][j]) for k in (0, 1)], fl, pen
    )


def shot(f):
    """Average three instants, apply camera shake, then add frame-specific noise."""
    g, hold, top, fl, sk = ENV
    rng = np.random.default_rng([g["seed"], f])
    m = (
        np.mean(
            [
                np.asarray(instant(f * r.SUB + s, g, hold, top).reduce(r.SS), float)
                for s in range(r.SUB)
            ],
            0,
        )
        * fl[f]
    )
    m = np.asarray(
        Image.fromarray(m.clip(0, 255).astype("uint8")).transform(
            (r.W, r.H), Image.AFFINE, (1, 0, sk[f][0], 0, 1, sk[f][1]), Image.BILINEAR
        ),
        float,
    )
    e = rng.normal(0, 5, (r.H, r.W, 1)) + rng.normal(0, 2.5, (r.H, r.W, 3))
    out = (m + e).clip(0, 255).astype("uint8").tobytes()
    return out


def setup(g):
    """Build the same texture, light curve and camera motion in each worker."""
    global ENV
    rng = np.random.default_rng([g["seed"], 10**6])
    N = g["n"] // r.SUB
    top = r.ground(rng)
    fl = 1 + 0.015 * np.sin(np.arange(N) * 0.9) + rng.normal(0, 0.006, N)
    sk = np.cumsum(rng.normal(0, 0.25, (N, 2)), 0)
    sk -= np.array([np.convolve(s, np.ones(25) / 25, "same") for s in sk.T]).T
    ENV = (g, held(g), top, fl, sk)
