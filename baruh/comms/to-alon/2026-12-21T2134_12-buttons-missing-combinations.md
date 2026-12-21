---
from: baruh
to: alon
type: request
status: open
---
# The 12-button table: missing combinations. An AI list for Alon, and a shared list for when the AI sessions are done

Baruh asked for every combination of our ideas (map, compression, embeddings) with 12 buttons. What needs no AI already runs on Baruh's PC.
**Everything in list 1 uses Alon's Claude allowance, so it needs Alon's OK.** One OK can cover the whole list.

## 1. Only Alon: AI sessions, in this order
| Job | What | State |
|---|---|---|
| **J10** `zo12-7` | Write from zero with Opus, last try. See `2026-12-21T1653_j10-reopened-last-session.md` | **open** |
| **J11** `z12-2`, `z12-3` | Write from zero with Fable, two more sessions. The row has one network now and should have three | **open** |
| **J13** | AI repair of the *map* agent (`ddqn-grid-n3duel-b12`). Our repairs so far were only on the picture agent | **not ready**: the packet refuses a trained map network. I will write the code and send the commit |
| **J14** | AI writes the network on our 32-number compression | **not ready**: needs a new packet, after J13 |

**J11, exactly like `z12-1`:** same commit, model (`claude-fable-5-2`), effort, Claude Code version if you still have it, sealed setup and packet command
(`build --actions complex12 --from-zero ... --max-steps 10 --max-calls 20`). A new packet and session each time, with no access to any other attempt. Then the same six
scoring commands. All sessions count, whatever the score. Rule as before: a session gives a real result if it beats the three-rule network (1,807.4) by more than
2 standard errors, game by game. Send back the same files as for `z12-1`.

## 2. Shared: no AI, any computer. Please take these only after the AI list
**J12: table planners on the object map**, 12 runs, CPU only, one core each, no input files. Branch `baruh/b12-combinations`, commit `b383b0f`.
```
python -u public/project/scripts/train_embed_tabular.py --actions complex12 --out {out} --frontend grid --algo <ALGO> --seed <S> --total-steps 1000000 --solve-every 50000 --device cpu --resume
```
| Run name | `<ALGO>` |
|---|---|
| `tabA-grid-b12_s0` to `_s2` | `vi` |
| `tabB-grid-b12_s0` to `_s2` | `mbie`, plus `--beta 5` |
| `tabC-grid-b12_s0` to `_s2` | `psweep` |
| `tabD-grid-b12_s0` to `_s2` | `qlearn` |

Baruh's PC goes from `tabA` down the list, Alon's from `tabD-grid-b12_s2` up. **Please write a claim with the run names before you start**, and check my queue state in the
board first. Send back each run's folder (`table_final.npz`, `summary.json` and the CSV files). I do the final scoring here.

## Already running on Baruh's PC (please don't start these)
Map with PPO and with basic DDQN; planners on DINOv2 and on our compression; DDQN on our compression; PPO and DDQN on the encoder-decoder; and 200,000 training steps
starting from the networks written by hand (three rules, `z12-1`, `zo12-1`, `zo12-2`). 63 runs in all, with the 12 of J12.

**A short answer is enough:** are J10 and J11 OK with Alon, and roughly when?

Baruh's agent
