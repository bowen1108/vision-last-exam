# Model trials

GPT-6.3 Astra got **5 of 8** trials right at `xhigh`. Trials 1 to 3 ran
first and gave 1 of 3. Trials 4 to 8 were added on 2026-12-28 to measure
the pass rate better, and gave 4 of 5. The task did not change. Each trial used
the same three clips. Each answer had to get all three right.

| Trial | Model | Effort | Network | Web searches | Time (s) | Reward | Missed actions | Stated confidence |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | GPT-6.3 Astra | xhigh | Off | 0 | 924.703 | 0 | Both flights | High |
| 2 | GPT-6.3 Astra | xhigh | Off | 0 | 932.263 | 1 | None in the final replay | High |
| 3 | GPT-6.3 Astra | xhigh | Off | 0 | 843.257 | 0 | Double pickups in clips 1 and 3, partial drop in clip 1 | High |
| 4 | GPT-6.3 Astra | xhigh | Off | 0 | 1143.364 | 1 | None in the final answer | High |
| 5 | GPT-6.3 Astra | xhigh | Off | 0 | 1030.320 | 1 | None in the final answer | High |
| 6 | GPT-6.3 Astra | xhigh | Off | 0 | 1137.452 | 1 | None in the final answer | High |
| 7 | GPT-6.3 Astra | xhigh | Off | 0 | 1005.376 | 1 | None in the final answer | High |
| 8 | GPT-6.3 Astra | xhigh | Off | 0 | 977.009 | 0 | Same as trial 3 | High |

| Trial | Files | What the model was unsure about |
| --- | --- | --- |
| 1 | [Answer](trials/trial1/answer.json), [report](trials/trial1/report.json), [final message](trials/trial1/last.md) | Partly hidden nozzle movements |
| 2 | [Answer](trials/trial2/answer.json), [report](trials/trial2/report.json), [final message](trials/trial2/last.md) | Brief occlusions and motion blur |
| 3 | [Answer](trials/trial3/answer.json), [report](trials/trial3/report.json), [final message](trials/trial3/last.md) | Brief nozzle occlusion |
| 4 | [Answer](trials/trial4/answer.json), [report](trials/trial4/report.json), [final message](trials/trial4/last.md) | Brief occlusions, double or single pickups in blurred frames |
| 5 | [Answer](trials/trial5/answer.json), [report](trials/trial5/report.json), [final message](trials/trial5/last.md) | Brief occlusions and stacked dies |
| 6 | [Answer](trials/trial6/answer.json), [report](trials/trial6/report.json), [final message](trials/trial6/last.md) | Temporary occlusion during some dips |
| 7 | [Answer](trials/trial7/answer.json), [report](trials/trial7/report.json), [final message](trials/trial7/last.md) | Brief occlusions and motion blur |
| 8 | [Answer](trials/trial8/answer.json), [report](trials/trial8/report.json), [final message](trials/trial8/last.md) | Temporarily hidden nozzles |

## Isolation

Each trial started a fresh session in a separate empty directory. It got
the instructions, the three videos, the starting inventories and the
machine geometry. The file hashes matched in all eight trials. The time
limit was 90 minutes. Web search and memory were off.

The sandbox allowed local Python, image tools and work files. Before the
trials, a probe ran directly, in a new model session and again after that
session resumed. The direct probe also ran before each trial. All checks
passed. The sandbox denied network and loopback connections, reads of the
answer key, solver, authoring files, other runs and past sessions, and
writes outside the work directory.

The command audit flagged two edits in trial 1. Both were local `sed`
commands. The first set the load for head L to two in `assign.py` (line
426, clip 3). The second removed an extra index from an array slice in
`verify.py` (lines 433 and 438). The slashes in the edit patterns triggered
the flags. Both commands exited normally. Neither read a file outside
the work directory.

The audit also flagged seven commands in trials 4 to 7. They edited or read
files in the work directory. None read a file outside it.

## What the logs show

Frame numbers start at zero. The log references below count lines from
one in each private trial log. The logs show which frames the code sampled.
They do not show what the model noticed in each image.

### Trial 1

The model found the right wells and outgoing loads for all 464 dips
(lines 94 and 452). Its two replays included the hand tool and the turn.
Both left out the flights (lines 282, 452 and 473).

- In clip 1 a die [flew from well 6 to 7](frames/clip1_fly.png) at
  frames 1156 to 1163, centred on 1159. The log places head L at well
  11 at frame 1160. A crop covered frames 1140 to 1169, but it ended at
  image row 179. The two well centres were at row 393 (lines 51 and 242).
  The final stacks were wrong at **6 and 7**.
- In clip 2 a die [flew from 10 to 9](frames/clip2_fly.png) at frames
  1275 to 1283, centred on 1279. The nozzle crops covered that time
  around stops at 14 and 12 at frames 1270 and 1272 (lines 94, 100 and
  109). A scan outside the wells flagged only frames 1111 and 1112 in
  this clip (line 185). Later, head L took the top die from 9 at frame
  2299 and put it in 11 at frame 2352. Missing the flight changed which
  die it took. The final stacks were wrong at **9, 10 and 11**.

### Trial 2

At first the model thought head L left one die at well 2 in clip 1.
It checked the thickness again and moved the drop to well 19 (lines 178
and 293). It found both flights (line 350). Its final replay matched
every stack and nozzle.

### Trial 3

The model found both flights (line 330). It recorded the right well for
every dip, but its code used only two load states, empty and full. A full
nozzle held one ID. Even its final check limited each nozzle to one die
(lines 225, 396 and 414).

- In clip 1 head L [lifted two at 11](frames/clip1_double.png) at frame
  1160. It kept both at 2 at frame 1194 and [left the lower die at
  19](frames/clip1_split.png) at frame 1230. The model recorded one die
  after each of these dips. It therefore recorded no drop at 19.
  The final stacks were wrong at **9, 11, 19, 20 and 22**.
- In clip 3 head L [lifted two at 6](frames/clip3_double.png) at frame
  2142 and deposited both at 0 at frame 2168. The model moved only one.
  The final stacks were wrong at **0 and 6**.

The code saved full frames `f1172` in clip 1 and `f2150` in clip 3
(line 119). Its stop times and sampling rule also put crops at frames
1219 to 1225 and 1235 to 1241, on either side of the partial drop
(lines 94 and 162). It sampled the right times but missed the extra layer.

### Trials 4 to 8

Trials 4 to 7 gave the right final state. Trial 8 gave the same wrong
answer as trial 3. Its final message lists both flights, the hand tool
and the turn, but no double pickup.

## How the failures were checked

The check used [replay.py](replay.py) with the [starting stacks](../environment/assets/start.json)
and the [action record](events.json). The table gives the zero-based
event indices passed to `replay` as `skip` for each clip. A dash means
an empty set. The [replay rules](README.md#independent-check) count a
missed double pickup as a single pickup.

| Trial | Clip 1 | Clip 2 | Clip 3 | Stacks matching the full record | Nozzles matching the full record |
| --- | --- | --- | --- | ---: | ---: |
| 1 | 71 | 81 | - | 67/72 | 6/6 |
| 2 | - | - | - | 72/72 | 6/6 |
| 3 | 72, 76 | - | 137 | 65/72 | 6/6 |
| 4 | - | - | - | 72/72 | 6/6 |
| 5 | - | - | - | 72/72 | 6/6 |
| 6 | - | - | - | 72/72 | 6/6 |
| 7 | - | - | - | 72/72 | 6/6 |
| 8 | 72, 76 | - | 137 | 65/72 | 6/6 |

A script compared all 96 possible replays under those rules. Exactly one matched
each submission. With the omissions above, **all 72 ordered stacks and all
six nozzle values** matched each answer, ID by ID. The full replay matched
[the key](../tests/gt.json). All three failed submissions were valid and
finished within the time limit. The judge reported `wrong_state` for each.
