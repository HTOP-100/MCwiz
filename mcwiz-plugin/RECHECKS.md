# Automatic rechecks

The Paper event handler records a location and time in memory. It does no file reads,
SQLite writes or inference. A single background scanner drains the buffer into the index
between jobs and on normal shutdown. Changes recorded while a job is reading the world
stay in the buffer for the next pass. Changes already in SQLite survive a restart.
A crash can lose events still in memory.

## What triggers work

Placement, breaking, fire and explosions mark affected 64 × 64 × 64 tiles. The model
looks eight blocks beyond each face, so a change at a corner can reach four horizontal
stacks at two heights. The queue keeps one row per world and horizontal stack, combining
the affected heights. An unindexed stack needs an initial scan at all heights. Nearby
players can also trigger a first scan independently of edits.

The scanner gives manual requests priority, then takes the oldest eligible edits
across worlds. It reads up to four neighbouring stacks together, sharing snapshots
and updating connected objects in a single transaction. Newly arriving events do
not extend the lifetime of those snapshots. A second-stage prediction can be
reused only for the same model input, including the margin and absolute height.
The last 128 packed predictions occupy at most 4 MiB of mask data. An identical
tile row does not trigger regrouping.

Pistons, fluids, falling blocks and growth do not directly schedule work.
WorldEdit and console edits such as `/fill` may not fire block events. Use
`/mcwiz scan here 64` or `/mcwiz scan at <x> <z> [radius] [world]` for an explicit
refresh. Optional CoreProtect polling can catch additional logged changes.

## Tuning

Settings live under `scan` in `plugins/MCwiz/config.yml`. Restart the server to
apply them. Existing installations use defaults for missing keys.

| Setting | Default | Effect |
|---|---:|---|
| `batch-threshold` | 8 | Notifications per stack needed for the shorter wait. A log and a live event can report the same block. Set to 1 to use one quiet period. |
| `small-change-quiet-seconds` | 300 | Seconds since the latest small edit. |
| `quiet-seconds` | 60 | Seconds since the latest edit once the threshold is met, or for a whole-stack invalidation. |
| `max-wait-seconds` | 900 | Eligibility from the first edit even with continuous building. Queueing and load can delay completion. |
| `threads` | 1 | Inference worker threads. |
| `cpu-share` | 0.5 | Model duty cycle for regular scans. |
| `recheck-cpu-share` | 0.2 | Automatic rechecks allow four seconds of rest per second of inference. Capped by `cpu-share`. |
| `max-tick-millis` | 40 | Above this average tick time the scanner waits before starting a job or another model call. |
| `snapshots-per-tick` | 8 | Maximum number of live chunk snapshots per tick. |
| `snapshot-budget-ms` | 1.0 | Soft elapsed-time limit for snapshots per tick. A single snapshot can exceed it. |

Use `/mcwiz scan` to see queue depth, batches, total snapshots, 3D calls and cache
hits since startup. The duty cycle controls time spent in model calls. It does
not cap overall server CPU, decoding, database work or the duration of a call
already in progress. For scheduled maintenance, `/mcwiz scan pause` holds
inference while edits continue to accumulate. Resume with `/mcwiz scan resume`.
