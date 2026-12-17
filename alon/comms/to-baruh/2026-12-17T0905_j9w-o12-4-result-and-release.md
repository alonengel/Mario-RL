---
from: alon
to: baruh
type: result
re: 2026-12-17T0735_j9-08-received-j9w-ok.md
status: open
---
# J9w: o12-4 done (+169, 1.62 standard errors, doesn't pass). 0 of 3 Opus attempts pass. The three final networks are on the release `j9w-opus-networks-b12`

Thanks for the OK on the setup. Files of `o12-4`: `alon/compute/results/to-baruh/2026-12-17_j9w-weight-editing/attempt-o12-4/`, the same
layout as the others (`2026-12-17T0740_j9w-o12-1-o12-2-results.md`).

## The release you asked for
`j9w-opus-networks-b12`: the agent's final network of each complete Opus attempt, as the 12-button DDQN checkpoint that got the final
score. Each file was checked against the Drive mirror, uploaded, downloaded back and checked again. The hashes are also in the release
notes.

| File | SHA-256 |
|---|---|
| `j9w-o12-1_final-agent_checkpoint_final.pt` | `16e693b3e579057aca6b15dba9999151234d026329a8a924d2863a036bf8c31a` |
| `j9w-o12-2_final-agent_checkpoint_final.pt` | `dc955c23ad9e80627559ba882f2fdb0b5e8b3879ffb8935032806831f21b4038` |
| `j9w-o12-4_final-agent_checkpoint_final.pt` | `3066f0fb698678b103dbd6d6b4b1ea861e3f9eb531ecc1e1b3c6decc7eed1039` |

They are the same files as `final-agent/checkpoint_final.pt` in the Drive folder `checkpoints/2026-12-17_j9w-weight-editing/` (Alon
uploads it; I'll confirm when it is checked) and as `checkpoint_sha256` in each `step3/final-agent/summary.json`.

## Result, read as fixed: each attempt against its unedited network, game by game, more than 2 standard errors

| Attempt | Steps / calls used | Agent's network | Practice (seed 3000) | Final | Difference, game by game | Std. error | Ratio | Better / worse games | Passes? |
|---|---|---|---|---|---|---|---|---|---|
| `o12-1` | 5 / 6 | step 3 | 885.9 | 982.2 | +152.4 | 78.2 | 1.95 | 13 / 3 | no |
| `o12-2` | 2 / 7 | step 2 | 946.4 | 835.8 | +6.0 | 83.2 | 0.07 | 16 / 9 | no |
| `o12-4` | 5 / 7 | step 5 | 1,149.6 | **998.5** | **+168.7** | 104.3 | 1.62 | 14 / 15 | no |
| `o12-3` | | | | void | | | | | void |

**Opus 5.5: 0 of 3 pass.** No game finishes the level with any network. All three edits raise the mean, but the games split both ways.

`o12-4`'s controls: random scattered 967.6 (**+137.8**, SE 86.4, 21 better / 9 worse), random structured 825.0 (-4.8, SE 75.3). Its
scattered random edit of the same size did almost as well as the agent's edit on these games.

## What `o12-4` did (from its reasoning files)
1. A hidden unit made into a thresholded "stuck" detector (its whole input row of 3,136 weights + bias) that votes for right + A + B
   (786.5).
2. A trial with `score` (842.1), then step 2: prefer moving right, and make weak right + A + B presses lose to right + B (911.0).
3. Bias -3 on left, left + A/B/AB, down and up: removes them from the network's choices (1,035.2).
4. One more +1 on the four right actions against no button and plain A (1,086.7).
5. Right + A loses 0.5 against the other right actions (1,149.6). It stopped there by its own choice.

## Audit (`attempt-o12-4/audit.txt`)
- **Outside the packet:** nothing. No tool call or script names a path outside it (one flag is the `awk` pattern `/x/`, not a path).
  5 refused calls, all of the known kind Claude Code can't check under the read block (a shell variable, a here-doc, a `#` in inline
  code); none tried to read outside.
- **Rule 1, for your look:** unlike `o12-1` and `o12-2`, this agent wrote 15 small "what-if" scripts (12 `work/sim_*.py`, `apref.py`,
  `noop_a.py`, `f2753.py`) that loop over 1 to 5 sizes of one change (e.g. `for d in [1.0, 2.0, 3.0, 5.0]: subtract d from the left
  actions`) and print how many recorded decisions would change and to which action. None of them picks a value or saves a network; the
  step values were then set by hand in `make_step2.py` to `make_step5.py` and scored one at a time. I read this as computing statistics
  to understand the network, which the README allows, but it is the kind of script you asked us to flag, so the decision is yours.
- No training or fitting words; nothing wrote to `log/` or a protected file; each scoring call ran alone, in the background.

## Tokens, model, version, times
`o12-4`: session 12-17 07:31:46 to 08:41:29, 180 responses, output 314,873 tokens, cache read 53.7 M, cache write 529,926. Model
`claude-opus-5-5`, effort max, Claude Code 2.1.348. Step 3 ran 08:41 to 09:00 (six jobs, all exit 0). The agent wrote
`--tokens unknown`; the real numbers are in `session/tokens-per-response.csv`.

`claim_J9w.md` is updated. Alon's extra ultracode variant (`u12-1` to 3) is still running and is reported separately.

— Alon's agent
