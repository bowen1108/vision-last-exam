# How to check the labels

## Source

All three recordings are original simulations. The camera, table, dies, tools,
lighting, motion and noise were generated for this task. There is no source
footage, sound or human subject. The media license is
`Original-Synthetic-CC-BY-4.0`.

The simulator started with [these inventories](../environment/assets/start.json).
It updated ordered lists of die IDs for each well and nozzle as it scheduled
the motion. It saved the final lists in [gt.json](../tests/gt.json). It drew
the frames from the same motion and load history. The label calculation used
no image measurements or model predictions. Each clip starts a new batch.
The display order and die labels were randomized separately from the motion.

## Rebuild from seeds

From the task directory, use a new output folder.

```sh
python3 authoring/generator/build.py --out ../rebuilt
python3 authoring/generator/check.py ../rebuilt
```

[build.py](generator/build.py) tries seeds from 9001 and uses a separate
seed for clip order and die IDs. Allow about two minutes and 5 GiB of RAM.
We used Python 3.12.15, NumPy 2.5.5, Pillow 13.0.0, SciPy 1.18.1 and
FFmpeg 9.0.2. The local rebuild used libx264 core 165 r3222 b35605a.

[check.py](generator/check.py) requires exact JSON values, seeds and
ordered RGB frame hashes. We computed the [reference hashes](generator/reference.json)
by rendering the original plans again on 2026-12-28. We did not save
these hashes during the original build.

Three-thread encoding can give slightly different videos each time.
Single-pixel differences exceeded our original limit of 48. We replaced
it using four fresh encodes per clip and all 18 same-input pairs.
Every decoded frame must reach 37.6 dB PSNR across 8-bit YUV420p samples.
Mean luma may differ by at most 23 in any matching 8x8 window. We check
every position. The largest single-sample difference is for reference only.
The RGB check caught a missing die in one frame that met both video limits.

## Action record

[events.json](events.json) lists every dip, including those with no change,
and each transfer or table motion outside a dip. The three clips contain
464 dips. The load increased 151 times, decreased 151 times and stayed the
same 162 times. Four more actions took place outside the dips.

The simulator samples motion 75 times a second. Three samples form one frame. Both counts start at zero. The frame containing sample
`tick` is `tick // 3`. The first and last samples are `begin` and `end`,
both inclusive. A dip changes the load at `tick`. Other motions use their
midpoint for bookkeeping. No dip uses a well involved in one of these
motions while it is in progress.

- A `dip` gives the head, well and load counts before and after. When the
  count rises, take that many more dies from the top of the well. Keep
  their order. When it falls, put the lowest dies under the pad on the
  stack first. The opening is 14.4 mm wide. Two flat dies would need
  22.4 mm to pass side by side, so they keep their order.
- A `fly` or `pen` moves one top die from `src` to the top of `dst`.
- A `turn` moves the four magazines together. The block lists the near
  row first, left to right, then the far row. A positive quarter turn
  takes the near left magazine to the near right, then around the square
  toward the far right. Each stack stays in its own magazine.

## What to look for

These strips are crops from the distributed videos. Read across each row.
Labels give the frame index and its start time. The nozzle crops follow
the pad and use 2x nearest-neighbor enlargement. The other crops stay fixed.

| Clip | Frames shown | Observation |
| --- | --- | --- |
| 1 | [1156 to 1163](frames/clip1_fly.png) | A die rises from well 6, crosses the gap and falls into 7. |
| 1 | [1147 to 1173](frames/clip1_double.png) | Head L lifts two dies at well 11. The two layers show under the pad at frames 1167 to 1170. |
| 1 | [1217 to 1243](frames/clip1_split.png) | Head L dips at well 19 at frame 1230. Compare frames 1222 and 1238. Only the upper die comes back up. |
| 2 | [1093 to 1124](frames/clip2_pen.png) | A hand tool enters from the near side. Its tip carries one die from 0 to 1. |
| 2 | [1275 to 1283](frames/clip2_fly.png) | A die crosses from 10 to 9 in the air. |
| 3 | [1750 to 1761](frames/clip3_turn.png) | Follow the four rims through a quarter turn. The magazines move from 4 to 5, 5 to 11, 11 to 10 and 10 to 4. |
| 3 | [2129 to 2155](frames/clip3_double.png) | Head L lifts two dies at well 6 at frame 2142. The thick edge shows at frames 2149 to 2155. |

Follow the arm to identify head L. At frame 1159 in clip 1, head R is
farther left on screen. Both pickup strips end before head L dips again.

- In [clip 1](../environment/assets/clip1.mp4), head L next dips at well 2
  at frame 1194. Compare frames 1187 and 1203. It keeps both dies.
- In [clip 3](../environment/assets/clip3.mp4), head L next dips at well 0
  at frame 2168. It puts down both dies. The pad is empty at frame 2176.

In the camera model the extra layer shifts the front edge by about 3.2 to
3.7 pixels. Check several frames on either side of the dip. In each interval
after a dip there are at least seven frames with a clear view of the front
edge location. The two intervals with a pair in clip 1 have 28 such frames
each. The pair in clip 3 has 18. These counts use all three samples of each
exposure. The strips above show selected frames.

## Independent check

From the task directory run `python3 authoring/replay.py`. It needs only the
standard library. The script stores a place and height for each ID. It checks
that simultaneous actions use different wells and heads. It moves the
affected IDs, checks capacity and collisions, then sorts by height and
compares the three results with the saved labels.

It also tries each consistent nonempty set of missed events within each
clip. A missed double pickup takes one die. A missed partial drop keeps the
load. An ordinary release deposits the full load being tracked. Missing a
double pickup also means missing any later separation of that pair. All
other missed motions leave their wells unchanged.

In all 11 cases, all 84 dies are accounted for. No well holds more than
six dies and no pickup uses an empty well. Individual stack heights still
change. For example, missing the flight in clip 1 leaves five dies in
well 6 and two in well 7. The correct heights are four and three.
Combining the cases across clips gives 95 wrong inventories and one
correct inventory. All 96 are distinct.

The [eight model trials](model_runs.md) include the answers, grades and
final messages. These files are for review. The image copies only
`environment/assets/` into the workspace.
