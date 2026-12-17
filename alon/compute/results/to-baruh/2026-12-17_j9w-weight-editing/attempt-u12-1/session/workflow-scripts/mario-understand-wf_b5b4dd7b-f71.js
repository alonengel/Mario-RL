export const meta = {
  name: 'mario-understand',
  description: 'Build a per-decision state table, then analyse baseline failure modes and hidden units in parallel',
  phases: [
    { title: 'Tooling', detail: 'Mario locator + per-decision state table for any call' },
    { title: 'Analyse', detail: 'stuck states, pipe jumps, enemies/late level, unit semantics' },
  ],
}

const SHARED = `You are helping hand-edit a small neural network that plays Super Mario Bros level 1-1. Working folder: <packet> (Git Bash path <packet>). Read README.md there first (it defines the task, network and game mechanics) and skim mario_tool.py (forward() is the exact computation).

HARD RULES (breaking any of these ruins the experiment):
- NEVER run mario_tool.py in any form (no baseline/score/step/status/tokens). Scoring calls are limited; only the lead runs them.
- Never create or modify files outside <packet>\\work\\ . Never modify base.npz, config.json, mario_tool.py or anything in log/. Put your files only under work/analysis/<your-area>/ (given below).
- Do not read any file outside <packet>. No internet. Do not install packages (numpy and torch are available; no PIL/matplotlib/scipy/pandas).
- No training of any kind: no gradients/autograd, no optimizers, no regression / least squares / fitting, and no automated search over weight values (no sweeps that pick a value by an objective). Allowed: statistics to understand the network, and replaying a FEW hand-designed candidate edits offline (forward() on recorded observations) to measure how many recorded decisions they would change and where.
- Run Python as: cd <packet> && <python> work/<path>.py ARGS . Write scripts with the Write tool. The Bash permission checker blocks heredocs, shell for-loops with variables, and python launched after cd-ing into other directories, so do loops inside Python.

DATA: log/calls/000 = baseline run (30 games, 13143 decisions): result.json (per game: start_steps, length, max_x, end) and trace.npz with per-decision arrays episode, step, x_before, q (12), action, random (action forced at random), hidden (512 post-ReLU, float16), picture (newest 84x84 grayscale frame, uint8 0-255). The observation of row i is the pictures of rows i-3..i of the same episode (consecutive steps); 13053 of 13143 rows have all 4 recorded.
Helpers in work/scripts/util.py (add work/scripts to sys.path): load_call(call) -> (result, trace dict); stack_index / valid_rows / obs_for(trace, rows) -> uint8 (n,4,84,84); qh(weights, obs) -> (Q, hidden), exact; features(weights, obs) -> the 3136 conv features (index c*49+row*7+col); base() -> weights dict; write_png(path, img) and montage(images, cols, scale) for viewing pictures (open a PNG with the Read tool to see it). The offline replay is verified exact (max |dQ| 4e-5, argmax agreement 100%). Also work/scripts/episode.py CALL EP [FROM TO] and lastn.py CALL N EP... (print decisions with top-4 Q), show.py CALL EP FROM TO NAME [COLS] [SCALE] [ROW0] [ROW1] (renders contrast-stretched frames to work/img/NAME.png; please write your own images under your own folder instead).
Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up. Actions holding A: 2,4,5,7,9. A jump starts only when A goes from released to pressed while Mario stands on something; after landing, one decision without A is needed before the next jump. Holding A longer = higher jump; B = run. One decision = 4 frames. Q is the network's discounted (0.9) return estimate; the argmax is taken (ties -> lowest id), so only differences between actions matter.

WHAT WE KNOW (baseline score 758.8 = mean over 30 games of max x; median 722; 0/30 finished the level at x~3160):
- Where games end: 7 deaths at x 305-313 (first Goomba), ~13 games end at x 681-723 (pipe 3, 4 blocks tall, at x~736; 5 games stuck there until the 2000-decision limit; deaths at 722 are the Goomba that bounces between pipes 2 and 3 walking into Mario), ~6 at x 800-899 (pipe 4 at x~912; one stuck until the limit), a few further: 1122, 1231, 1244, 1410, 1792.
- Q is ~100 while running well and collapses toward 0 when the network expects no progress. 80% of all decisions are 'stuck' states with max Q < 5, mostly at x~612 (Mario standing on top of pipe 2 at the left screen edge after jumping back left) and at pipe bases x~722 / ~898. There the gaps between actions are tiny (0.003-0.3) and the policy alternates A / L+A+B / up / R+A: all but 'up' hold A, so no new jump can start; random actions occasionally release A.
- Unit 349 is ~13.6 active in stuck states vs 0.16 in normal ones; its 9.weight column pushes R+A+B down ~1.3 per unit of activation relative to the other actions (centred contribution about -14 in stuck states). Units 322, 367, 432, 379 also disfavour R+A+B there; 148, 446, 137, 463 favour it (work/scripts/stuck_units.py).
- Successful pipe-3 crossing (episode 9): jump started near x 670 and A was held continuously (R+A+B / A) for 6+ decisions. Failed crossing (episode 13): jump started at x 668 (R+A+B), A released the next decision (noop, small Q gap), short jump, Mario lands at the pipe base with A held, stuck.
- Linear 7: only ~70 of the 512 hidden units are strongly trained (weight-row L2 > 2); ~445 are near their random initialisation (row L2 ~0.6) with small 9.weight columns.
- 9.bias favours R+A+B (0.52) and R+B (0.32); the 12 rows of 9.weight are highly correlated (shared value-like component).`

const TOOL_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    script_path: { type: 'string' },
    table_path: { type: 'string' },
    columns: { type: 'array', items: { type: 'string' } },
    reliability: { type: 'string', description: 'how accurate each estimated column is, with failure cases' },
  },
  required: ['summary', 'script_path', 'table_path', 'columns', 'reliability'],
}

const ANALYSIS_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          claim: { type: 'string' },
          evidence: { type: 'string' },
          confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
        },
        required: ['claim', 'evidence', 'confidence'],
      },
    },
    candidate_edits: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          change: { type: 'string', description: 'precise: array, indices, delta or new value' },
          mechanism: { type: 'string' },
          expected_effect: { type: 'string' },
          offline_effect: { type: 'string', description: 'what offline replay on recorded observations showed, if done' },
          risks: { type: 'string' },
        },
        required: ['name', 'change', 'mechanism', 'expected_effect', 'risks'],
      },
    },
    report_path: { type: 'string' },
  },
  required: ['summary', 'findings', 'candidate_edits', 'report_path'],
}

phase('Tooling')
const tool = await agent(`${SHARED}

YOUR AREA: work/analysis/state/
YOUR TASK: build a per-decision STATE TABLE that four analysts will use right after you, for any scoring call (later calls will have the same trace format).
Write work/analysis/state/make_state.py CALL that writes work/analysis/state/state_CALL.npz (e.g. state_000.npz for call 0) plus a short work/analysis/state/README.md describing each column and how reliable it is. Run it for call 0.
Columns (one row per trace row, same order as trace.npz): episode, step, x_before, x_after (x_before of the next row of the same episode, else -1), dx; action, random, prev_action (-1 when unknown), a_held_prev (previous action holds A), qmax, qgap (top1 - top2), margin_A (Q[chosen] - best Q among A-holding actions other than the chosen) and margin_nonA (same for non-A actions) or another clear encoding of how close the A vs non-A choice was; Mario's position in the picture: mario_row_bottom (feet row), mario_col (centre column), found (bool); dy (feet-row change vs previous decision; negative = up); on_ground, airborne, ascending, descending estimates; can_jump (on ground and A not held in the previous decision); and anything else you find cheap and useful (e.g. camera x estimate, Mario screen x, blocked = pushing into an obstacle without moving).
Locating Mario: the picture is the whole 256x240 NES screen squeezed to 84x84 (one picture pixel is about 3.05 x 2.86 screen pixels). The sky is a uniform 137; the ground bricks start at row ~72; small Mario is 16x16 screen px (about 5x6 picture px). His level x is x_before; screen x = level x - camera x; the camera only scrolls right and keeps Mario at most around mid-screen; calibrate this from frames. Use any robust method (column band from a camera estimate + blob detection against background; templates cut from clean frames; frame differences compensated for scrolling ...). Mario's colours (red, brown, skin) are distinct from sky but similar in brightness to Goombas, so use the expected column band.
VALIDATE visually: render at least 30 diverse frames (different x regions, jumping, standing on pipes, near enemies, stuck at the left screen edge) with a marker at your estimate, look at them with the Read tool, and report accuracy honestly, including failure cases. Keep it practical: aim for something reliable within ~25 minutes of work rather than perfect.`,
  { label: 'state-table', phase: 'Tooling', schema: TOOL_SCHEMA })

const toolNote = tool
  ? `A per-decision STATE TABLE for call 0 is available: ${tool.table_path} (built by ${tool.script_path}; columns: ${tool.columns.join(', ')}). Reliability notes from its author: ${tool.reliability}. Use it, but spot-check anything important against pictures.`
  : `The state-table builder failed; estimate whatever state you need yourself.`
log(tool ? `state table ready: ${tool.table_path}` : 'state table step failed')

const ANALYSTS = [
  {
    key: 'stuck',
    task: `YOUR AREA: work/analysis/stuck/
QUESTION: How exactly does the network get trapped in 'stuck' states (max Q < 5; at the top of pipe 2 at the left screen edge x~612, at pipe-3 base x~722, at pipe-4 base x~898 and the left edge x~811), and what minimal, principled edit to the editable arrays would make it escape AND cross the pipe instead?
Cover: (1) every stuck episode: how it entered the stuck state, Mario's posture (standing, on pipe, A held?), what actions it cycles through, how random actions occasionally release A and what happens next, and whether it ever escapes; (2) the representation: which hidden units define the stuck state (349 and others), how their activation depends on what is on screen (is it specific to being blocked near a tall pipe, or does it also fire in normal play?), and what part of each action's Q comes from them; (3) the escape problem for a memoryless policy (4-frame stack): with A already held, choosing an A action never jumps and choosing a non-A action forever never jumps either, unless the observation changes. Work out a concrete action pattern that does escape (e.g. run right releasing A, so the state changes and the normal pipe-approach behaviour takes over; or release then press when the frames show standing still), using the real dynamics visible in the data (e.g. what happened after random releases, after 'up' choices).
(4) Propose 1-3 candidate edits (exact arrays/indices/deltas), each with a mechanism, and REPLAY them offline on the recorded observations: report how decisions change in stuck states vs. normal states (counts by x region and by state type), and the collateral risk. Remember only argmax changes matter, and that 80% of recorded rows are stuck rows from just 6 games, so report per-episode/per-situation, not just pooled counts.`,
  },
  {
    key: 'pipes',
    task: `YOUR AREA: work/analysis/pipes/
QUESTION: How does the network execute jumps over the pipes (pipe 1 x~448, pipe 2 x~608, pipe 3 x~736 (4 blocks), pipe 4 x~912 (4 blocks)), why does it fail at pipes 3 and 4, and what edit would make its jumps over tall pipes succeed more often?
Cover: (1) every approach to each pipe in call 0: take-off position, horizontal speed at take-off (dx), how many consecutive decisions A was held after take-off, whether A was released early (and the Q gap of that pivotal decision), random actions involved, outcome (cleared / blocked / died); contrast successful and failed approaches quantitatively; (2) is 'A released during the ascent' the main failure, or take-off too early/late/too slow? (3) the representation: which hidden units are active during the ascent near tall pipes and how they push A-holding vs non-A actions; (4) candidate edits (exact arrays/indices/deltas) that would make the network hold A (with right) during the ascent near pipes without breaking other behaviour (landing needs one A release before the next jump; jumping over Goombas; normal running). REPLAY them offline on recorded observations and report decision changes in ascent-near-pipe states vs elsewhere. Keep in mind the final score is measured on unseen games with different random starts, so prefer mechanisms that generalise.`,
  },
  {
    key: 'enemies',
    task: `YOUR AREA: work/analysis/enemies/
QUESTION: Why does Mario die to enemies and in the later level, and is any of it fixable by a principled edit?
Cover: (1) the 7 deaths at x 305-313 (first Goomba) versus the 23 games that got past it: jump timing (take-off x, speed), A-hold duration, random actions involved, where the Goomba was (look at pictures), what the network's Q showed; is the failure systematic (e.g. jumping too early/late, jump cut short, landing on the Goomba's side) and which decision was pivotal; (2) deaths at x 681-686 and 722-723 (Goomba between pipes 2 and 3), 800-899 (between pipes 3 and 4), and the later deaths 1122, 1231, 1244, 1410, 1792 (pits? enemies?) — classify each with evidence (pictures); (3) the representation: which hidden units respond to a nearby enemy and how they push actions; (4) candidate edits (exact arrays/indices/deltas) with a mechanism, replayed offline on recorded observations, reporting decision changes near enemies vs elsewhere. Be honest if a failure looks like bad luck (random actions, random start timing) rather than a fixable policy flaw.`,
  },
  {
    key: 'units',
    task: `YOUR AREA: work/analysis/units/
QUESTION: What do the hidden units of Linear 7 represent and how does each push the 12 action values, so that edits can be targeted?
Cover: (1) a dictionary of the ~70 strongly trained units (weight-row L2 > 2): activation statistics overall and by situation (x region, stuck vs normal, on ground vs airborne/ascending/descending, moving vs blocked, enemy near if you can tell), the spatial pattern of their 7.weight row over the 7x7 grid of conv features (where on screen they look), and their centred 9.weight column (which actions they favour/disfavour); group them into functional families; (2) whether the ~445 near-initialisation units matter (how much of the action differences they produce) and which units are never active (candidates to repurpose); (3) decision sensitivity: distributions of the Q gap between the chosen action and each alternative, by situation type (normal running, airborne, near obstacles, stuck), i.e. how big a bias or weight change flips decisions where; (4) the role of 9.bias and of the shared (value-like) component of 9.weight; (5) which units would be the cleanest handles for: 'hold A during an ascent', 'release A right after landing', 'escape a stuck state by going right', 'jump over an approaching Goomba'. No edits need to be replayed by you, but you may propose some.`,
  },
]

phase('Analyse')
const results = await parallel(ANALYSTS.map(a => () =>
  agent(`${SHARED}

${toolNote}

${a.task}

Write a detailed markdown report to your area (report_path) with numbers and the scripts you used, then return the structured summary.`,
    { label: `analyse:${a.key}`, phase: 'Analyse', schema: ANALYSIS_SCHEMA })
    .then(r => ({ key: a.key, ...r }), e => ({ key: a.key, error: String(e) }))))

return { tool, results: results.filter(Boolean) }
