"""Rebuild the three batches, their ledgers and their videos from seeds."""

import argparse
import json
import platform
import re
import struct
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

import numpy as np
import PIL
import rig as r
import scene as s
import scipy

# The second draw sets both the display order and the new die labels.
FIRST_SEED = 9001
SHUFFLE_SEED = 140910341816870201562053353191640857557
SPECS = (("turn", "double"), ("fly", "pen"), ("double", "split", "fly"))
NAMES = ("clip1", "clip2", "clip3")
END = s.ticks(100)
DIES = 84
SIZE = 19 * 1024**2 // 2


def clear(g, k, j):
    """Test the entire front edge against both moving heads."""
    edge = np.array([[x, -r.DIE, z] for x in np.linspace(-r.DIE, r.DIE, 13) for z in (0, r.THICK)])
    p = edge[None] + np.c_[g["pos"][k][j], g["z"][k][j]][:, None]
    blocked = (
        r.off_screen(p) | r.hidden(p, k, g["pos"][k][j]) | r.hidden(p, 1 - k, g["pos"][1 - k][j])
    )
    return ~blocked.any(1) & (g["z"][k][j] > 2)


def clear_frames(g, k, a, b):
    ix = np.arange(a // r.SUB + 1, b // r.SUB)
    return ix[
        clear(g, k, (ix[:, None] * r.SUB + np.arange(r.SUB)).ravel()).reshape(-1, r.SUB).all(1)
    ]


def visible(g, k, d, nxt):
    # A double pickup needs both edges clear at every sample of an exposure.
    start, stop = d["mid"], nxt["mid"]
    ids = clear_frames(g, k, start, stop)
    if d["out"] == 2:
        shifted = dict(g, z=list(g["z"]))
        shifted["z"][k] = g["z"][k] - r.THICK
        ids = np.intersect1d(ids, clear_frames(shifted, k, start, stop))
    return ids


def good_view(g):
    """Recheck the finished paths at full temporal resolution."""
    for k, h in enumerate("LR"):
        dips = [d for d in g["items"] if d.get("head") == h]
        for d, nxt in zip(dips, dips[1:] + [dict(mid=END)]):
            d["shown"] = len(visible(g, k, d, nxt))
            if d["shown"] < (s.NEED_TWO if d["out"] == 2 else s.NEED):
                return "front edge"
    for e in g["items"]:
        if e["kind"] == "dip":
            continue
        j = np.arange(e["s"], e["s"] + e["m"] + 1)
        pts = np.array([s.points(e, t) for t in j])
        if e["kind"] == "fly":
            rim = np.concatenate([r.square(*r.well(i), 0, 0, r.RIM + 1) for i in s.wells_of(e)])
            pts = np.concatenate([pts, np.tile(rim, (len(j), 1, 1))], 1)
        for k in (0, 1):
            if r.hidden(pts, k, g["pos"][k][j]).any():
                return e["kind"] + " obscured"
    return None


def candidate(seed, kinds):
    rng = np.random.default_rng(seed)
    duration = 97
    events = s.pick_events(rng, [k for k in kinds if k in ("turn", "fly", "pen")], duration)
    if events is None:
        return None, "event spacing"
    paths = s.plan(rng, duration, events)
    if paths is None or paths[3] > END:
        return None, "motion"
    pos, z, dips, n = paths
    for a in (pos, z):
        for k in (0, 1):
            a[k] = np.concatenate([a[k], np.repeat(a[k][-1:], END - n, axis=0)])
    for e in events:
        e["mid"] = e["s"] + e["m"] // 2
    result = s.play(rng, dips, events, "double" in kinds, "split" in kinds, DIES)
    if result is None:
        return None, "action or load"
    start, items, final, hold, odd = result
    assert odd == len(kinds) and s.replay(start, items) == (final, hold, True)
    assert max(map(len, hold.values())) <= 1
    # Every consistent omission must leave a legal but different inventory.
    for skip in s.views(items, odd):
        alt, hands, ok = s.replay(start, items, skip)
        if not ok or (alt, hands) == (final, hold) or any(len(v) > 1 for v in hands.values()):
            return None, "omission " + str(skip)
    g = dict(seed=seed, start=start, items=items, final=final, hold=hold, pos=pos, z=z, n=END)
    reason = good_view(g)
    return (None, reason) if reason else (g, "accepted")


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def plan():
    counter = FIRST_SEED
    plans = []
    for spec in SPECS:
        while True:
            g, why = candidate(counter, spec)
            print(counter, ",".join(spec), why, flush=True)
            counter += 1
            if g is not None:
                plans.append(g)
                break
    rng = np.random.default_rng(SHUFFLE_SEED)
    order = rng.permutation(len(plans))
    labels = rng.permutation(np.arange(1000, 10000))[: DIES * len(plans)].reshape(len(plans), DIES)
    out = {}
    for name, i, ids in zip(NAMES, order, labels):
        g = plans[i]
        m = dict(zip(sorted(x for q in g["start"] for x in q), map(int, ids)))
        g["start"] = [[m[x] for x in q] for q in g["start"]]
        g["final"] = [[m[x] for x in q] for q in g["final"]]
        g["hold"] = {h: [m[x] for x in q] for h, q in g["hold"].items()}
        assert s.replay(g["start"], g["items"]) == (g["final"], g["hold"], True)
        out[name] = g
        print(
            name, "seed", g["seed"], "dips", sum(d["kind"] == "dip" for d in g["items"]), flush=True
        )
    return out


def record(e):
    if e["kind"] == "dip":
        return dict(
            kind="dip",
            tick=e["mid"],
            begin=e["s0"],
            end=e["s1"] - 1,
            head=e["head"],
            well=e["well"],
            before=e["in"],
            after=e["out"],
        )
    row = dict(kind=e["kind"], tick=e["mid"], begin=e["s"], end=e["s"] + e["m"])
    if e["kind"] == "turn":
        row.update(block=s.wells_of(e), quarters=e["q"])
    else:
        row.update(src=e["a"], dst=e["b"])
    return row


def pack(plans, out):
    assets = out / "environment/assets"
    dump(assets / "machine.json", r.machine())
    dump(assets / "start.json", {k: g["start"] for k, g in plans.items()})
    dump(
        out / "authoring/events.json",
        {k: [record(e) for e in g["items"]] for k, g in plans.items()},
    )
    dump(
        out / "tests/gt.json",
        {
            k: dict(wells=g["final"], **{h: q[0] if q else 0 for h, q in g["hold"].items()})
            for k, g in plans.items()
        },
    )
    print("wrote geometry, starts, events, ground truth")


def versions():
    # Read the encoder ID from a one-frame probe. The shipped files omit SEI.
    version = subprocess.check_output(["ffmpeg", "-version"], text=True).split()[2]
    probe = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "32x32",
            "-i",
            "-",
            "-frames:v",
            "1",
            "-c:v",
            "libx264",
            "-f",
            "h264",
            "-",
        ],
        input=bytes(32 * 32 * 3),
    )
    match = re.search(rb"x264 - (core [^;]+?) - H\.264", probe)
    if not match:
        raise RuntimeError("could not identify libx264")
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=PIL.__version__,
        ffmpeg=version,
        libx264=match[1].decode("ascii"),
    )


def render(g, path):
    """Bound the queue and feed frames in order, independent of worker timing."""
    hashes = []
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{r.W}x{r.H}",
        "-r",
        str(r.FPS),
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "760k",
        "-minrate",
        "760k",
        "-maxrate",
        "760k",
        "-bufsize",
        "760k",
        "-x264-params",
        "nal-hrd=cbr:force-cfr=1:scenecut=0:keyint=100",
        "-bsf:v",
        "filter_units=remove_types=6",
        str(path),
    ]
    with get_context("spawn").Pool(2, s.setup, (g,)) as pool:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            waiting = deque()
            count = g["n"] // r.SUB
            with proc.stdin:
                for i in range(count + 3):
                    if i < count:
                        waiting.append(pool.apply_async(s.shot, (i,)))
                    if i < 3:
                        continue
                    pixels = waiting.popleft().get()
                    hashes.append(sha256(pixels).hexdigest())
                    proc.stdin.write(pixels)
                    if len(hashes) % 500 == 0:
                        print(path.stem, "frames", len(hashes), flush=True)
            if proc.wait():
                raise RuntimeError(f"{path.name}: encoder failed")
    return hashes


def payload_size(path):
    # A different encoder may need more room than the original CBR target.
    with path.open("rb") as stream:
        for kind in (b"ftyp", b"free", b"mdat"):
            size, tag = struct.unpack(">I4s", stream.read(8))
            if tag != kind or size < 8:
                raise ValueError("unexpected MP4 layout")
            if kind == b"mdat":
                return size - 8
            stream.seek(size - 8, 1)


def distribute(path, assets, goal):
    # The encoder already uses CBR. Equalize the few remaining bytes left by
    # SEI removal with an AVC filler NAL, then pad the container with free space.
    data = bytearray(path.read_bytes())

    def word(offset):
        return struct.unpack_from(">I", data, offset)[0]

    def put(offset, value):
        struct.pack_into(">I", data, offset, value)

    sections = {}
    offset = 0
    while offset < len(data):
        assert word(offset) >= 8
        sections[bytes(data[offset + 4 : offset + 8])] = offset
        offset += word(offset)
    assert list(sections) == [b"ftyp", b"free", b"mdat", b"moov"] and offset == len(data)
    md, mo = sections[b"mdat"], sections[b"moov"]
    table = data.index(b"stsz", mo)
    rate = data.find(b"btrt", mo)
    count = word(table + 12)
    sizes = table + 16
    assert count == END // r.SUB and word(table + 8) == 0 and word(table - 4) == 20 + 4 * count
    assert sum(word(sizes + 4 * i) for i in range(count)) == word(md) - 8
    add = goal - (word(md) - 8)
    if add < 6:
        raise ValueError("AVC payload exceeds the filler target")
    last = sizes + 4 * (count - 1)
    put(last, word(last) + add)
    put(md, 8 + goal)
    if rate != -1:
        assert word(rate - 4) == 20
        put(rate + 12, goal * 8 // 100)
    data[mo:mo] = struct.pack(">IB", add - 4, 12) + bytes([255]) * (add - 6) + bytes([128])
    extra = SIZE - len(data)
    if extra < 8:
        raise ValueError("encoded video above budget")
    data.extend(struct.pack(">I4s", extra, b"free") + bytes(extra - 8))
    (assets / path.name).write_bytes(data)
    print(path.name, "frames", count, "AVC bytes", goal, "distributed", SIZE, flush=True)
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new or empty output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("choose a new or empty output directory")
    start = time.monotonic()
    tools = versions()
    print("Tools", json.dumps(tools), flush=True)
    plans = plan()
    pack(plans, out)
    record = dict(tools=tools, first_seed=FIRST_SEED, shuffle_seed=SHUFFLE_SEED, clips={})
    # Three clips in parallel. Each has two render processes and one encoder.
    with TemporaryDirectory(dir=out) as tmp:
        paths = {name: Path(tmp) / (name + ".mp4") for name in NAMES}
        with ThreadPoolExecutor(len(plans)) as threads:
            jobs = {name: threads.submit(render, g, paths[name]) for name, g in plans.items()}
            hashes = {name: job.result() for name, job in jobs.items()}
        goal = max(9466500, max(map(payload_size, paths.values())) + 6)
        for name, frames in hashes.items():
            digest = sha256(bytes.fromhex("".join(frames))).hexdigest()
            print(name, "RGB24", digest, flush=True)
            mp4 = distribute(paths[name], out / "environment/assets", goal)
            record["clips"][name] = dict(
                seed=plans[name]["seed"], rgb_sha256=digest, mp4_sha256=mp4, frames=frames
            )
    dump(out / "build.json", record)
    print(f"Build complete in {time.monotonic() - start:.3f} s")


if __name__ == "__main__":
    main()
