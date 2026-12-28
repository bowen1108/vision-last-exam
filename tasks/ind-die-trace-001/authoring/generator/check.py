"""Compare an out-of-tree rebuild with this task and its RGB reference."""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
FILES = (
    "environment/assets/start.json",
    "environment/assets/machine.json",
    "tests/gt.json",
    "authoring/events.json",
)
FRAMES = 2500
WIDTH, HEIGHT = 960, 540
SAMPLES = WIDTH * HEIGHT * 3 // 2
# Derived from repeat encodes of identical RGB inputs. See the authoring notes.
MIN_PSNR = 37.6
MAX_BLOCK = 23


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def invalid(value):
    raise ValueError(f"invalid JSON number {value}")


def read(path):
    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid
    )


def compare(a, b, path):
    """Compare types and every value. Only object key order is immaterial."""
    if type(a) is not type(b):
        raise ValueError(f"{path}: type differs")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{path}: different keys {a.keys() ^ b.keys()}")
        for k in a:
            compare(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"{path}: lengths {len(a)} and {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    elif a != b:
        raise ValueError(f"{path}: expected {a!r}, got {b!r}")


def decode(path, *output):
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "rawvideo",
        "-threads:v",
        "1",
        *output,
        "-",
    ]


def frame_hashes(path):
    # Hash each decoded frame, retaining its time and size checks.
    data = subprocess.check_output(decode(path, "-f", "framehash", "-hash", "sha256"), text=True)
    lines = data.splitlines()
    if not {"#tb 0: 1/25", "#dimensions 0: 960x540", "#hash: SHA256"}.issubset(lines):
        raise ValueError(f"{path.name}: unexpected frame format or time base")
    hashes = []
    for line in lines:
        if line.startswith("#"):
            continue
        *fields, digest = (part.strip() for part in line.split(","))
        i = len(hashes)
        if list(map(int, fields)) != [0, i, i, 1, SAMPLES] or not re.fullmatch(
            "[a-f0-9]{64}", digest
        ):
            raise ValueError(f"{path.name}: invalid frame {i}")
        hashes.append(digest)
    if len(hashes) != FRAMES:
        raise ValueError(f"{path.name}: expected {FRAMES} frames, got {len(hashes)}")
    return hashes


class Metrics(NamedTuple):
    min_psnr: float
    max_block: float
    max_sample: int
    psnr_frame: int | None
    block_frame: int | None


def block_difference(y):
    """Largest absolute difference of mean luma, over all full 8x8 windows."""
    # Sum signed differences. Each step doubles the side of the window.
    # Every top-left position survives, and 64 * 255 fits in int16.
    for step in (1, 2, 4):
        y = y[:, step:] + y[:, :-step]
        y = y[step:, :] + y[:-step, :]
    return int(np.abs(y).max()) / 64


def errors(a, b):
    def stream(path):
        return subprocess.Popen(decode(path, "-f", "rawvideo"), stdout=subprocess.PIPE)

    worst_sse, maximum, block = 0, 0, 0.0
    psnr_frame = block_frame = None
    with stream(a) as left, stream(b) as right:
        for i in range(FRAMES):
            x = left.stdout.read(SAMPLES)
            y = right.stdout.read(SAMPLES)
            if len(x) != SAMPLES or len(y) != SAMPLES:
                raise ValueError(f"{a.name}: short frame {i}")
            if x == y:
                continue
            diff = np.subtract(
                np.frombuffer(x, np.uint8), np.frombuffer(y, np.uint8), dtype=np.int16
            )
            # PSNR includes all three planes. Only the first plane is luma.
            sse = int(np.square(diff, dtype=np.int32).sum(dtype=np.int64))
            delta = block_difference(diff[: WIDTH * HEIGHT].reshape(HEIGHT, WIDTH))
            maximum = max(maximum, int(np.abs(diff).max()))
            if sse > worst_sse:
                worst_sse, psnr_frame = sse, i
            if delta > block:
                block, block_frame = delta, i
        if left.stdout.read(1) or right.stdout.read(1):
            raise ValueError(f"{a.name}: extra frames")
        if left.wait() or right.wait():
            raise ValueError(f"{a.name}: decode failed")
    psnr = 10 * math.log10(255**2 * SAMPLES / worst_sse) if worst_sse else math.inf
    return Metrics(psnr, block, maximum, psnr_frame, block_frame)


def within_limits(m):
    return m.min_psnr >= MIN_PSNR and m.max_block <= MAX_BLOCK


def video(name, out):
    path = Path("environment/assets") / (name + ".mp4")
    a, b = TASK / path, out / path
    left, right = frame_hashes(a), frame_hashes(b)
    equal = sum(x == y for x, y in zip(left, right))
    m = errors(a, b) if equal != FRAMES else Metrics(math.inf, 0.0, 0, None, None)
    ok = within_limits(m)
    return ok, (
        f"{name}: MP4 bytes equal={a.read_bytes() == b.read_bytes()}, "
        f"decoded frames equal={equal}/{FRAMES}, "
        f"min PSNR={m.min_psnr:.6f} dB at {m.psnr_frame} (margin {m.min_psnr - MIN_PSNR:+.6f}), "
        f"max 8x8 luma mean difference={m.max_block:.6f} at {m.block_frame} "
        f"(margin {MAX_BLOCK - m.max_block:+.6f}), "
        f"max sample difference={m.max_sample} (reported only), "
        f"{'within' if ok else 'outside'} limits"
    )


def records(out, reference):
    for name in FILES:
        compare(read(TASK / name), read(out / name), name)
        identical = (TASK / name).read_bytes() == (out / name).read_bytes()
        print(f"{name}: values match, bytes equal={identical}")

    record = read(out / "build.json")
    for key in ("first_seed", "shuffle_seed"):
        compare(reference[key], record[key], key)
    clips = record["clips"]
    if not isinstance(clips, dict) or clips.keys() != reference["clips"].keys():
        raise ValueError("unexpected clip names")
    for name, expected in reference["clips"].items():
        clip = clips[name]
        compare(expected["seed"], clip["seed"], name + ".seed")
        hashes = clip["frames"]
        if (
            not isinstance(hashes, list)
            or len(hashes) != FRAMES
            or any(not re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
        ):
            raise ValueError(f"{name}: malformed RGB frame hashes")
        # The reference binds every binary frame digest in order.
        digest = sha256(bytes.fromhex("".join(hashes))).hexdigest()
        compare(expected["rgb_sha256"], digest, name + ".RGB24")
        compare(digest, clip["rgb_sha256"], name + ".build digest")
        print(f"{name}: seed {clip['seed']}, {FRAMES} RGB frame hashes match, SHA-256 {digest}")
        # Bind each local file to its own record, independently of the published MP4.
        data = (out / "environment/assets" / (name + ".mp4")).read_bytes()
        compare(clip["mp4_sha256"], sha256(data).hexdigest(), name + ".mp4_sha256")


CHECK_ERRORS = (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError)


def check(out):
    start = time.monotonic()
    reference = read(HERE / "reference.json")
    exact = True
    try:
        records(out, reference)
    except CHECK_ERRORS as exc:
        print(f"Record or RGB error: {exc}")
        exact = False

    # Measure decoded images even if the records differ.
    videos_ok = True
    print(
        f"Limits: min PSNR >= {MIN_PSNR} dB, max 8x8 luma mean difference <= {MAX_BLOCK}",
        flush=True,
    )
    with ThreadPoolExecutor(3) as threads:
        jobs = {name: threads.submit(video, name, out) for name in reference["clips"]}
        for name, job in jobs.items():
            try:
                ok, detail = job.result()
                print(detail, flush=True)
                videos_ok = videos_ok and ok
            except CHECK_ERRORS as exc:
                print(f"{name} video error: {exc}")
                videos_ok = False
    print(f"Elapsed {time.monotonic() - start:.3f} s")
    return exact, videos_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        exact, videos_ok = check(args.directory.resolve())
    except CHECK_ERRORS as exc:
        print(f"Check error: {exc}")
        exact = videos_ok = False
    success = exact and videos_ok
    print(f"Frames before encoding and records match: {'YES' if exact else 'NO'}")
    print(
        f"Encoded videos within limits: {'YES' if videos_ok else 'NO'} | Overall: {'PASS' if success else 'FAIL'}"
    )
    sys.exit(0 if success else 1)
