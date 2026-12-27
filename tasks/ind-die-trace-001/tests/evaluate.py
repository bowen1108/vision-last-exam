"""Offline, exact scoring of three inventories."""
import argparse
import json
import stat
from pathlib import Path

LIMIT = 1024 * 1024


class Invalid(ValueError):
    pass


def object_fields(pairs):
    result = {}
    for key, value in pairs:
        if key != key.strip() or key in result:
            raise Invalid("duplicate or padded key")
        result[key] = value
    return result


def not_integer(_):
    raise Invalid("expected integer literals")


def read_answer(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise Invalid("not a regular file")
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise Invalid("file too large")
    return json.loads(data.decode("utf-8"), object_pairs_hook=object_fields,
                      parse_float=not_integer, parse_constant=not_integer)


def inventory(row):
    if type(row) is not dict or set(row) != {"wells", "L", "R"}:
        raise Invalid("wrong clip fields")
    wells = row["wells"]
    if type(wells) is not list or len(wells) != 24:
        raise Invalid("expected 24 stacks")
    ids = []
    for stack in wells:
        if type(stack) is not list or len(stack) > 6:
            raise Invalid("invalid stack")
        if any(type(x) is not int or x <= 0 for x in stack):
            raise Invalid("invalid die ID")
        ids.extend(stack)
    for side in ("L", "R"):
        die = row[side]
        if type(die) is not int or die < 0:
            raise Invalid("invalid nozzle value")
        if die:
            ids.append(die)
    if len(ids) != len(set(ids)):
        raise Invalid("repeated die ID")
    return set(ids)


def judge(pred, truth):
    try:
        answer = read_answer(pred)
        if type(answer) is not dict or answer.keys() != truth.keys():
            raise Invalid("wrong clip keys")
        for clip in truth:
            if inventory(answer[clip]) != inventory(truth[clip]):
                raise Invalid("wrong inventory")
    except FileNotFoundError:
        return {"reward": 0, "status": "missing"}
    except (OSError, ValueError, RecursionError, OverflowError):
        return {"reward": 0, "status": "invalid"}
    correct = answer == truth
    return {"reward": int(correct), "status": "correct" if correct else "wrong_state"}


def main():
    parser = argparse.ArgumentParser()
    for key in ("gt", "pred", "reward", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    truth = read_answer(args.gt)
    result = judge(args.pred, truth)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    args.reward.write_text(str(result["reward"]) + "\n")


if __name__ == "__main__":
    main()
