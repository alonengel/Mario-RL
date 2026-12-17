export const meta = {
  name: 'mario-baseline-analysis',
  description: 'Offline analysis of the baseline Mario DQN trace: failure mechanisms, stuck regime, jump phase, unit atlas, synthesis',
  phases: [
    { title: 'Investigate', detail: '4 failure/mechanism analysts + 3 unit-atlas agents, offline only' },
    { title: 'Synthesize', detail: 'merge reports into ranked candidate hand edits' },
  ],
}

const COMMON = `Read work/BRIEF.md (in <packet>) and README.md FIRST and obey every hard rule in BRIEF.md:
never run mario_tool.py baseline/score/step/tokens, no game play, no training/fitting/automated weight search, only files
inside <packet>, write only inside your own output folder. Python is <python>
(Git Bash: <python>); write code to .py files in your folder and run them from <packet>.
Be evidence-driven: quote numbers, episodes, x positions, and save PNG montages you actually looked at (Read tool).
Be honest about uncertainty. Keep REPORT concise but complete (aim for 150-400 lines).`

const INV_SCHEMA = {
  type: 'object',
  properties: {
    report_path: { type: 'string' },
    key_findings: { type: 'array', items: { type: 'string' } },
    candidate_edits: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          change: { type: 'string' },
          rationale: { type: 'string' },
          offline_effect: { type: 'string' },
          risk: { type: 'string' },
        },
        required: ['change', 'rationale'],
      },
    },
    caveats: { type: 'array', items: { type: 'string' } },
  },
  required: ['report_path', 'key_findings'],
}

const ATLAS_SCHEMA = {
  type: 'object',
  properties: {
    atlas_path: { type: 'string' },
    units: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          unit: { type: 'integer' },
          detects: { type: 'string' },
          confidence: { type: 'string' },
          regime: { type: 'string' },
          favours: { type: 'string' },
        },
        required: ['unit', 'detects'],
      },
    },
  },
  required: ['atlas_path', 'units'],
}

const INVESTIGATORS = [
  {
    name: 'low-regime',
    prompt: `You are the 'low-regime' analyst. Output folder: work/analysis/low-regime/. ${COMMON}
Question: what is the network's LOW/stuck regime (Qmax <= 5), what triggers it, and what action preferences does it produce in each situation?
1. Partition low-regime rows of call 000 into sub-situations using x_before, the episode end and time-to-end: (i) standing at a pipe base (x ~594, ~722, ~898, not moving), (ii) retreat / left-edge loop (after the episode reached its max x, Mario at lower x), (iii) last ~10 decisions before a death, (iv) other. Count rows per sub-situation and per episode.
2. For the units that dominate the low regime (129, 432, 463, 335, 137, 322, 349, 244, 379, 367 and the always-on 148, 446) find what they detect: montages of top-activating and typical frames, and test simple hypotheses with statistics (e.g. fires when the screen does not scroll / the 4 input pictures are nearly identical; fires when a tall pipe is right in front of Mario; fires when Mario is near the left screen edge). Also: at the first decision of each episode where Qmax drops below ~5, what is on screen, and which units switched on / off?
3. Decompose Q in each sub-situation: per-unit contribution h_u*(W9[a,u]-W9[b,u]) of the chosen action a vs R+A+B (4), R+B (3), R+A (2). Which units make R+A+B lose?
4. Report the offline effect (argmax changes on the rebuilt rows; Linear-9 edits do not change hidden, so recorded hidden or cached features suffice) of exactly these three hand edits, each alone: E1a: m = W9.mean(0); b9[4] += 3; W9[4] -= (3/90)*m (a bonus to R+A+B of ~3 when the value readout v = m.h is ~0 and ~0 when v ~ 90). E1b: the same for action 3 (R+B). E1c: for u in {349, 367}: W9[4,u] = W9[:,u].mean(). For each: fraction of rows whose argmax changes split by regime (Qmax <= 5, 5-50, > 50) and sub-situation, the new action histogram, and every changed row with Qmax > 50 (episode, x, old->new, old gap).
5. Say which action the low regime SHOULD prefer in each sub-situation, given the jump rule (A must be released for one decision before a jump can start) and that a stuck Mario's frames are nearly static (a memoryless policy repeats its choice).
Write work/analysis/low-regime/REPORT.md.`,
  },
  {
    name: 'jump-phase',
    prompt: `You are the 'jump-phase' analyst. Output folder: work/analysis/jump-phase/. ${COMMON}
Question: can we tell, from recorded pictures and from the network's hidden units, when Mario is ascending, descending, or on the ground? This decides whether an edit can make Mario release A while descending (in Super Mario Bros holding A only matters while rising; landing with A held blocks the next jump).
1. Build a Mario locator for the 84x84 pictures (work/analysis/jump-phase/locate.py). Hints: Mario's NES colours map to gray ~92 (red), ~172 (skin), ~125 (olive) on sky 137, but other objects share gray levels; differences between consecutive pictures after compensating the horizontal scroll (estimate the shift from the ground rows ~74-83 or background) isolate moving objects; Mario is usually near picture column 33-40 while the screen scrolls, further left when he retreats. Validate visually with a marker drawn on montages (save PNGs and look at them) for at least 40 varied frames; report accuracy honestly.
2. Label each rebuilt row as GROUND, UP or DOWN from Mario's y over the 4 pictures of its input. Sanity-check against jump physics (a jump starts when A goes released->pressed on the ground; ascent up to ~8 decisions with A held; descent ~3-5 decisions).
3. For each of the 67 active hidden units (work/alive_units.npy): firing rate and mean activation in GROUND / UP / DOWN and in the last decision before landing. Find units (or simple sums of a few) that separate DOWN from UP and from GROUND; report separation numbers (fraction of DOWN rows above a threshold vs UP/GROUND rows above it). No fitted models.
4. For decisions whose chosen action holds A: the A-advantage Q[a] - Q[twin without A] (twins 2->1, 4->3, 5->0, 7->6, 9->8) by phase and regime (Qmax > 20 or not). How often does Mario land with A held, and how often is the next jump attempt then blocked?
5. If a DOWN detector exists, report the offline effect of: for detector units u, W9[twin,u] += c and W9[A-variant,u] -= c for the 5 pairs, with c chosen by reasoning so that the typical change in DOWN rows is about +1 for the twins (state c and why): argmax changes in DOWN, UP and GROUND rows, by regime.
Write work/analysis/jump-phase/REPORT.md.`,
  },
  {
    name: 'first-goomba',
    prompt: `You are the 'first-goomba' analyst. Output folder: work/analysis/first-goomba/. ${COMMON}
Question: why do 7 of 30 baseline games die at x 305-313 (first Goomba) while 23 survive it, and what is the smallest robust change of decision that would save them?
1. For all 30 episodes extract decisions from x ~150 until x > 340 or death. Print compact sequences and render montages for the 7 deaths and 5-6 survivors (look at them).
2. Mechanism of each death: when did Mario jump, was A held at landing, was the Goomba hit from the side, would a jump at decision k (with A released before) have saved him? Use the jump rule (one decision without A after landing). Note start_steps and random actions.
3. For the critical decisions, list the Q vector (relative to max), the active hidden units and their per-unit contributions to the gap between the chosen and the life-saving action(s). Compare with the same region in survivors.
4. Which units/features are specific to 'Goomba approaching on the ground ahead of Mario'? Evidence: activation vs Goomba distance, montages.
5. Propose (do not apply or score) at most 3 concrete hand edits that would change the critical decisions, and report their offline effect on the critical rows AND on all other rows (fraction of argmax changes per regime; list changed rows with Qmax > 50).
Write work/analysis/first-goomba/REPORT.md.`,
  },
  {
    name: 'pipe-zone',
    prompt: `You are the 'pipe-zone' analyst. Output folder: work/analysis/pipe-zone/. ${COMMON}
Question: what happens between x ~560 and ~920 (pipe 2 blocks Mario at x ~594, pipe 3 at ~722, pipe 4 at ~898; Goombas walk between pipes)? 18 of 30 baseline games end there.
1. For each episode describe its passage: approach to each pipe (speed from x_before differences, when the jump started, whether A was released before it, whether the jump cleared the pipe), stalls (length, how it got out), deaths (Goomba? while stuck?), time-outs. Table: episode, pipe, outcome, decisions spent, mechanism.
2. Successful vs failed approaches to pipes 3 and 4: at what x did successful jumps start, at what speed, and what did the net choose at the same x in failures? Montages.
3. When Qmax collapses below ~5 near a pipe: what is on screen, which hidden units switch on/off, per-unit contributions to Q[L+A+B]-Q[R+A+B] and Q[A]-Q[R+A+B].
4. Deaths at the pipe base: decisions between arriving at the base and death, where the Goomba came from, whether an immediate jump would have avoided it.
5. Estimate for this zone what fraction of failures would be prevented by (a) never retreating left at a pipe base, (b) landing with A released so the next jump can start at once, (c) earlier running jumps. Justify each with trace evidence.
Write work/analysis/pipe-zone/REPORT.md.`,
  },
]

const ORDER = [148, 446, 129, 432, 463, 335, 137, 322, 349, 244, 379, 367, 486, 93, 471, 267, 313, 343, 280, 480, 79, 102, 179, 170, 234, 427, 389, 248, 166, 92, 162, 132, 310, 447, 305, 411, 307, 230, 213, 273, 339, 227, 258, 20, 429, 181, 37, 15, 448, 189, 89, 70, 153, 370, 382, 228, 329, 399, 397, 510, 17, 421, 298, 122, 139, 26, 159]
const ATLAS = [0, 1, 2].map(k => ({ name: `unit-atlas-${'ABC'[k]}`, units: ORDER.filter((_, i) => i % 3 === k) }))

const atlasPrompt = a => `You are the '${a.name}' analyst. Output folder: work/analysis/${a.name}/. ${COMMON}
Task: characterize these hidden units of Linear 7 (they are among the 67 ever-active units in the baseline trace): ${a.units.join(', ')}.
For each unit u:
- firing rate overall and in LOW (Qmax <= 5) vs HIGH (Qmax > 50) rows; mean and max activation when active;
- mean activation per x bin of 50 (use rows of all episodes; also note if it is mostly from the stuck loops);
- a montage of its ~12 top-activating rows (prefer distinct episodes / x) and ~6 rows where it is weakly active; look at them;
- where it looks: reshape W7[u] to (64,7,7) and report the spatial cells (row, col) with the largest mass of |w| * mean feature (and the sign), i.e. which screen region drives it;
- a one-line description of what it seems to detect (object, motion, position), with confidence (high/medium/low);
- output effect: centered W9 column (W9[:,u] - mean over actions), the 2 most favoured and 2 most disfavoured actions, and the typical contribution size (mean activation when active x column).
Write work/analysis/${a.name}/ATLAS.md: a summary table at the top, then one short section per unit.`

phase('Investigate')
const tasks = [
  ...INVESTIGATORS.map(v => () => agent(v.prompt, { label: v.name, phase: 'Investigate', schema: INV_SCHEMA }).then(r => ({ name: v.name, ...r }))),
  ...ATLAS.map(a => () => agent(atlasPrompt(a), { label: a.name, phase: 'Investigate', schema: ATLAS_SCHEMA }).then(r => ({ name: a.name, ...r }))),
]
const results = (await parallel(tasks)).filter(Boolean)
log(`${results.length}/7 analysts returned`)

phase('Synthesize')
const synth = await agent(`You are the synthesis analyst. Output: work/analysis/SYNTHESIS.md. ${COMMON}
Read work/BRIEF.md, then every report: ${results.map(r => r.report_path || r.atlas_path).join(', ')} (all under <packet>).
Structured summaries the analysts returned (JSON): ${JSON.stringify(results).slice(0, 60000)}
Produce work/analysis/SYNTHESIS.md with:
1. A consolidated causal picture of the baseline failures (which mechanism explains which games), reconciling contradictions between reports (say which evidence is stronger and why).
2. A unit map: the hidden units that matter for the failures, grouped by what they detect, with their output effects.
3. A ranked list of candidate hand edits (exact array changes: which entries of 7.weight/7.bias/9.weight/9.bias, by how much, and the reasoning that fixes the size), each with mechanism, offline evidence (argmax changes on recorded rows, by regime), expected gain (which games), and generalization risks. Prefer edits whose logic is general (applies to every pipe / every Goomba / every landing), not tied to specific test games.
4. What the first scoring step should be and what to look for in its trace. Note open questions.
Verify any number you rely on by re-running a quick check yourself when a report is ambiguous.`, { label: 'synthesis', phase: 'Synthesize', schema: {
  type: 'object',
  properties: {
    memo_path: { type: 'string' },
    summary: { type: 'string' },
    ranked_edits: { type: 'array', items: { type: 'object', properties: {
      name: { type: 'string' }, change: { type: 'string' }, mechanism: { type: 'string' },
      evidence: { type: 'string' }, expected_gain: { type: 'string' }, risk: { type: 'string' } }, required: ['name', 'change'] } },
  },
  required: ['memo_path', 'summary', 'ranked_edits'],
} })
return { results, synth }
