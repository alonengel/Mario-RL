# <YYYY-MM-DD>_<slug>

<!-- Copy this file to experiments/<stage>/<YYYY-MM-DD>_<slug>/README.md and fill in every field. -->

| Field | Value |
|---|---|
| Stage | `stage-N-...` |
| Author | <member> |
| Date | YYYY-MM-DD |
| Git commit | `<sha>` |
| Machine | <member's PC / Alon's node>, <GPU>, <backend>, torch <version>, Python <version> |
| Config | `config.yaml` (in this folder) |
| Seeds | 0, 1, 2 |
| Total steps per seed | |
| Wall time | |
| Heavy outputs | <machine>: `runs/<stage>/<algo>_<reward>_<level>_s<seed>/` |

## Command
```
python public/project/... --config ... --seed 0 --out {out}
```

## Question
What this experiment tests, in one or two sentences.

## Results
| Run | Completion rate | Max x-progress | Mean return | Steps to milestone |
|---|---|---|---|---|
| s0 | | | | |

Plots: `learning_curve.png` (if any).

## Notes
What went wrong, what to change next time, anything surprising.
