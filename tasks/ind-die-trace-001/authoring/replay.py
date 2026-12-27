"""Independent audit from the complete action record. Standard library only."""
from itertools import combinations, product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def label(event):
    if event["kind"] != "dip":
        return event["kind"]
    return {(0, 2): "double", (2, 1): "split"}.get((event["before"], event["after"]))


def replay(start, events, skip):
    # Track a location and vertical rank for each ID. There are no stack
    # operations on a mutable list of wells in this calculation.
    require(len(start) == 24 and all(len(q) <= 6 for q in start), "invalid stack sizes")
    loc = {die: (w, i) for w, ids in enumerate(start) for i, die in enumerate(ids)}
    require(len(loc) == sum(map(len, start)) == 84, "invalid initial inventory")

    def height(place):
        return sum(w == place for w, _ in loc.values())

    def move(src, dst, amount, bottom=False):
        n, m = height(src), height(dst)
        require(0 < amount <= n and src != dst, "invalid source")
        require(m + amount <= (6 if isinstance(dst, int) else 2), "overflow")
        first = 0 if bottom else n - amount
        for die, (place, rank) in loc.items():
            if place == src:
                if first <= rank < first + amount:
                    loc[die] = (dst, m + rank - first)
                elif rank >= first + amount:
                    loc[die] = (src, rank - amount)

    last_tick = -1
    busy_until = {}
    for index, e in enumerate(events):
        require(last_tick <= e["tick"] and 0 <= e["begin"] <= e["tick"] <= e["end"] < 7500,
                "invalid timeline")
        last_tick = e["tick"]
        if e["kind"] == "dip":
            places = [e["well"], e["head"]]
            require(e["head"] in ("L", "R"), "invalid head")
        elif e["kind"] == "turn":
            places = e["block"]
        else:
            places = [e["src"], e["dst"]]
        for p in places:
            require(p in range(24) or p in ("L", "R"), "unknown location")
            require(busy_until.get(p, -1) < e["begin"], "overlapping actions")
            busy_until[p] = e["end"]
        if e["kind"] == "dip":
            h, w = e["head"], e["well"]
            before, after = e["before"], e["after"]
            if not skip:
                require(height(h) == before, "incoming load")
            if before == 0 and after:
                require(height(h) == 0, "unexpected load")
                move(w, h, 1 if index in skip else after)
            elif before and not after:
                move(h, w, height(h), bottom=True)
            elif before != after:
                require((before, after) == (2, 1), "unexpected load change")
                if index not in skip:
                    require(height(h) == 2, "split without a pair")
                    move(h, w, 1, bottom=True)
            if not skip:
                require(height(h) == after, "outgoing load")
        elif index in skip:
            continue
        elif e["kind"] == "turn":
            a, b, c, d = e["block"]
            cycle = [a, b, d, c]
            shift = {w: cycle[(k + e["quarters"]) % 4] for k, w in enumerate(cycle)}
            loc = {die: (shift.get(w, w), i) for die, (w, i) in loc.items()}
        else:
            require(e["kind"] in ("pen", "fly"), "unknown transfer")
            move(e["src"], e["dst"], 1)
        require(len(set(loc.values())) == len(loc), "overlapping dies")

    def inventory(w):
        order = sorted((i, die) for die, (place, i) in loc.items() if place == w)
        require([i for i, _ in order] == list(range(len(order))), "gap")
        return [die for _, die in order]

    end = {"wells": [inventory(w) for w in range(24)]}
    for h in ("L", "R"):
        ids = inventory(h)
        require(len(ids) <= 1, "unresolved load")
        end[h] = ids[0] if ids else 0
    return end


def main():
    starts = json.loads((ROOT / "environment/assets/start.json").read_text())
    records = json.loads((ROOT / "authoring/events.json").read_text())
    truth = json.loads((ROOT / "tests/gt.json").read_text())
    require(starts.keys() == records.keys() == truth.keys(), "clip keys")
    total = 0
    cases = {}
    for clip, events in records.items():
        full = replay(starts[clip], events, set())
        require(full == truth[clip], "incorrect reference state")
        print(clip, len(events), "actions, full replay matches")
        cases[clip] = [full]
        rare = {i: label(e) for i, e in enumerate(events) if label(e)}
        for size in range(1, len(rare) + 1):
            for omit in combinations(rare, size):
                missing = [rare[i] for i in omit]
                # A one-die pickup cannot leave a pair to separate later.
                if "double" in missing and "split" in rare.values() and "split" not in missing:
                    continue
                alt = replay(starts[clip], events, set(omit))
                require(alt != full, "undetectable omission")
                cases[clip].append(alt)
                total += 1
                print(clip, "skip", "+".join(missing), "legal but wrong")
    print("PASS", len(starts), "full replays,", total, "consistent nonempty omissions")
    wrong = 0
    for choices in product(*(range(len(group)) for group in cases.values())):
        if any(choices):
            prediction = {k: cases[k][i] for k, i in zip(cases, choices)}
            require(prediction != truth, "missed event with correct joint state")
            wrong += 1
    print("PASS", wrong, "nonempty combinations across clips, all legal and wrong")


if __name__ == "__main__":
    main()
