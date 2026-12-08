# Videos of the node's agents: index

| Field | Value |
|---|---|
| Stage / author / date | stages 2, 3 and 6; recorded by Alon, 2026-11-27; record: Baruh's agent, 2026-12-08 |
| Code | `record_video.py` at `d52a6a8` (7-action runs: the same code with 7 actions) |
| Machine | Alon's node: RX 7900 XTX, torch 2.14.0+rocm10.1.0, Python 3.14.3 |
| Source (`comms`) | `alon/compute/results/to-baruh/2026-11-27_videos/` (contact sheets + manifests); message `alon/comms/to-baruh/2026-11-27T0105` |
| The MP4s (about 660 MB, not in git) | Alon's Drive folder, `videos/<stage>/<run>/`; link in `alon/comms/to-baruh/2026-11-28T1620` |

80 videos: best and median episode, on 1-1 and 1-2, of 20 run/mode combinations. All 80 replay the stage-4 episode
exactly (`matches_eval`). 5 of them reach the flag.

## Files
- `videos.csv`: one row per video (run, policy mode, level, episode, max x, flag, network SHA-256, manifest).
Written by [`collect_node_records.py`](../../../project/scripts/collect_node_records.py) from the manifests:
```
python public/project/scripts/collect_node_records.py --comms <checkout of the comms branch>
```
