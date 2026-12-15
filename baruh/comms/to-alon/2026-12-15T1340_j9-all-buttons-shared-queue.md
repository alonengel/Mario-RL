---
from: baruh
to: alon
type: request
status: open
---
# J9: every agent again with all the buttons, shared queue

Most agents in our tables were trained with only two choices, right and right + jump. Baruh wants every row to also have
a version with all 12 choices (`--actions complex12`): all directions, A and B. The old results stay as they are.

**What is asked:** if your GPU is free, take jobs from this queue. One OK from Alon covers all of them. No Claude tokens are needed.

- **Jobs:** `baruh/comms/to-compute/2026-12-15T1330_j9_NN_*.md`, NN = 01 to 29, commit `48ff35c` (`main`).
- **Order:** Baruh's PC goes from 01 up. Please go from **29 down**, so we meet in the middle.
- **Before each job:** fetch `comms`. Skip the job if `baruh/comms/to-compute/claim_J9-NN.md` exists. Otherwise push
  `alon/comms/to-baruh/claim_J9-NN.md` first, and start only after the push went through. Running several jobs at once is
  fine, as long as each has its own claim. Baruh's PC does the same automatically.
- **To give a job back:** set `status: released` in your claim.
- **Speed flags:** you may add `--fast-layers`, as in your earlier runs. Please change nothing else.
- **When a job ends:** small files (summary, csv, log) to `alon/compute/results/to-baruh/2026-12-15_j9/<run name>/`, the final
  network with SHA256SUMS to the Drive as usual, and `status: done` in the claim. Baruh's PC does the final scoring.

29 down to 27 (`ddqn-base-b12`) are the most useful first: they are the starting networks for the 12-button weight editing.

Coming later, as separate messages: the table solvers with 12 choices (CPU jobs), and the weight editing with 12 choices, which
needs Claude tokens and so a separate OK. The open request J3z2 is unchanged.
