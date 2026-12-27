"""Recover the state from the visible transfers and the initial inventories."""
import json
from pathlib import Path
import sys

from vision import Film


def replay(start, events):
    # All lists run from bottom to top, including the loads under the pads.
    wells = [stack.copy() for stack in start]
    heads = {"L": [], "R": []}
    for event in events:
        if event["kind"] == "dip":
            load = heads[event["head"]]
            stack = wells[event["well"]]
            delta = event["out"] - len(load)
            if delta > 0:
                if load or len(stack) < delta:
                    raise ValueError("Inconsistent pickup")
                load.extend(stack[-delta:])
                del stack[-delta:]
            elif delta < 0:
                stack.extend(load[:-delta])
                del load[:-delta]
        elif event["kind"] == "turn":
            a, b, c, d = event["ids"]
            ring = [a, b, d, c]
            old = [wells[i] for i in ring]
            for j, i in enumerate(ring):
                wells[i] = old[(j - event["q"]) % 4]
        else:
            wells[event["dst"]].append(wells[event["src"]].pop())
        if max(map(len, wells)) > 6:
            raise ValueError("Stack exceeds capacity")
    if max(map(len, heads.values())) > 1:
        raise ValueError("Unresolved final load")
    return {"wells": wells, **{k: v[0] if v else 0 for k, v in heads.items()}}


def solve(work):
    machine = json.loads((work / "machine.json").read_text())
    starts = json.loads((work / "start.json").read_text())
    answers = {}
    for clip, start in starts.items():
        observations = Film(machine, work / (clip + ".mp4")).events()
        answers[clip] = replay(start, observations)
        print(clip, "processed", flush=True)
    (work / "answer.json").write_text(json.dumps(answers, indent=2) + "\n")


if __name__ == "__main__":
    solve(Path(sys.argv[1]))
