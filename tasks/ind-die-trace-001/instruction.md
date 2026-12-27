# Trace the dies in a sorting machine

A sorter has lost its transfer log. To trace a batch of chips, recover the exact location of every die at the end of each recording. A die is a small square piece of silicon. The dies look alike. Their IDs exist only in the inventory.

## Files

- `/workspace/clip1.mp4`, `/workspace/clip2.mp4` and `/workspace/clip3.mp4` are independent, continuous recordings. Each lasts 100 seconds at 25 frames per second. There is no audio.
- `/workspace/start.json` gives the starting inventory for each clip. The keys are `clip1`, `clip2` and `clip3`. Each value is an array of 24 stacks in position order. Each stack lists die IDs from **bottom to top**. The last ID is on top. An empty stack is `[]`.
- `/workspace/machine.json` gives the camera and machine geometry. Lengths are in millimetres, times in seconds and image dimensions and focal length in pixels. The table is at z = 0. Positive x points right, positive y away from the camera and positive z up. The camera points from `position` toward `looks_at`, which projects to the image centre. The array `positions` gives the centre of each well in position order.

## Reading the scene

The table has four rows of six positions. Row 0 is nearest the camera, at the bottom of the image. Column 0 is on the left. Count rows away from the camera and columns to the right, starting at zero. The position index is `6 * row + column`, from 0 through 23.

Each position has a magazine with a deep well. You cannot see the stack inside. A well holds at most six dies. The top is the only way in or out. Dies stay flat and face up. They cannot pass through one another. Each clip starts with 84 dies. No die enters or leaves the machine.

Head `L` extends from the left and head `R` from the right. Each has a nozzle with a round pad. Both start empty. When a head stops over a well, the nozzle can dip into the well and come back up. A normal dip has one of three results.

1. An empty nozzle picks up the top die.
2. A loaded nozzle puts its die on top of the stack and comes up empty.
3. Nothing changes. An empty nozzle stays empty or a loaded nozzle keeps its die.

The heads can block each other from view. Use the frames before and after a dip to check the nozzle.

The machine may depart from these normal rules, and this description does not list every action. Account for everything visible in the recordings that changes where a die is.

## What to submit

Write one UTF-8 JSON object to `/workspace/answer.json`. This is a schema sketch. Replace each placeholder with a JSON value.

```text
{
  "clip1": {"wells": <array of 24 stacks>, "L": <integer>, "R": <integer>},
  "clip2": {"wells": <array of 24 stacks>, "L": <integer>, "R": <integer>},
  "clip3": {"wells": <array of 24 stacks>, "L": <integer>, "R": <integer>}
}
```

- For each clip, give the state at the end of its last frame. Use the same position order and bottom-to-top stack order as in the starting inventory. Each stack is an array of zero to six positive integer IDs.
- For each nozzle, write the ID of the die it holds at the end or the integer `0` if empty. Do not put a nozzle value in an array.
- Use every ID from that clip's starting inventory exactly once across all wells and both nozzles. Do not use any other ID.
- Use exactly the keys shown, with the same case. Object key order does not matter. Do not repeat keys, add fields or pad keys with whitespace. Use only integer literals for numbers. Fractions, exponent notation, strings in place of numbers, booleans, null and non-finite numbers are invalid.
- Submit a regular file. Symbolic links are invalid. Its size must be at most 1,048,576 bytes. Do not include a byte order mark, comments or other text.

## Scoring

The reward is 1 only if all three final inventories match exactly, including stack order and both nozzle values. There is no tolerance or partial credit. Any other result, including a missing or invalid file, scores 0.
