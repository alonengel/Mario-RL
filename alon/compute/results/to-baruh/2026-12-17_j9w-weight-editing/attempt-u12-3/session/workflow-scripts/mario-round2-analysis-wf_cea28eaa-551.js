export const meta = {
  name: 'mario-round2-analysis',
  description: 'Round 2: hand-buildable descent/landing detectors from conv features + analysis of call 001 failure clusters',
  phases: [
    { title: 'Investigate', detail: '2 detector investigators + 3 zone analysts on call 001, offline only' },
    { title: 'Synthesize', detail: 'merge into ranked step-2 candidate edits' },
  ],
}

const COMMON = `Read work/BRIEF.md (in <packet>; the "UPDATE after step 1" section first) and README.md FIRST and obey
every hard rule in BRIEF.md: never run mario_tool.py baseline/score/step/tokens, no game play, no training / fitting /
regression / least squares / gradients / automated search over weight values, only files inside <packet>, write
only inside your own output folder. Python is <python> (Git Bash: <python>);
write code to .py files in your folder and run them from <packet> (no inline python -c, no shell variables).
Be evidence-driven: quote numbers, episodes, x positions; save PNG montages and actually look at them with the Read tool.
Be honest about uncertainty. Keep your REPORT concise but complete (150-400 lines).`

const RULE_DETECTOR = `Rules for building a detector by hand: you may compute statistics (per-feature means, percentiles, rank
AUCs, correlations) to understand which conv features carry the signal, then hand-pick a SMALL interpretable set (at most
~20 features, ideally one or a few channels over the grid cells where Mario can be) and set their weights by a simple
stated rule (e.g. +1 or -1 divided by the feature's typical size, equal weights within a channel), plus a threshold bias read
off a distribution. Do NOT run regression / least squares / logistic fits / gradient steps, and do NOT loop over many candidate
weight or threshold values picking the best by a score; justify each choice in words. The detector becomes a NEW hidden unit:
pick one of the 445 never-active units (work/alive_units.npy lists the 67 active ones), set its 7.weight row and 7.bias, and
propose its 9.weight column. Report the exact arrays (save them as .npy in your folder) and their offline separation.`

const INVESTIGATORS = [
  {
    name: 'descent-detector',
    prompt: `You are the 'descent-detector' investigator. Output folder: work/analysis/descent-detector/. ${COMMON}
Goal: find out whether a hand-built hidden unit can tell DESCENDING (Mario in the air moving down) from RISING and from
STANDING, so that a W9 column can make Mario release A while falling (A has no effect while falling in SMB, and landing with
A held blocks the next jump: the main failure mechanism). Round 1 found no single conv feature with AUC(DOWN vs UP) > 0.69,
but it pooled all rows and never conditioned on Mario's position on screen.
1. Use call 000 labels (work/analysis/jump-phase/labels.npz phase; loc.npz feet row y, screen x m) and the conv features
   (work/cache/feat_000.npz; feature index = c*49 + row*7 + col; each 7x7 cell sees ~36x36 picture pixels with stride 8:
   cell row r covers picture rows 8r..8r+35, cell col c covers picture cols 8c..8c+35). Mario's picture column is usually
   ~38-43 while the screen scrolls. Restrict to rows where Mario's screen x is near the scroll position, and condition on
   his feet-row band (e.g. bands of ~8 picture rows): within each band, compute per-feature AUC for DOWN vs UP and DOWN vs
   GROUND. Look for channels that are direction-selective CONSISTENTLY across height bands (with the selective cell moving
   with Mario's height). Also inspect the first conv layer (0.weight, shape (32,4,8,8); the 4 input pictures are oldest
   first): which filters weight the newest vs oldest picture with opposite signs (temporal-difference filters)? This is
   background to make the selection interpretable.
2. If such channels exist, hand-assemble ONE detector unit following the rules below, and report: firing rate and mean
   activation in DOWN / UP / GROUND / LAND rows, split HIGH (Qmax>20) vs LOW regime, per height band; fraction of UP rows in
   ascent decisions 1-4 where it fires (these must stay ~0: releasing A early in a rise cuts the jump).
3. Propose its W9 column for the release: for the 5 pairs (A-action -> twin without A: 2->1, 4->3, 5->0, 7->6, 9->8) add +c
   to the twin and -c to the A-action (zero elsewhere), with c set by reasoning from the activation level in DOWN rows and the
   A-advantage there (round 1: HIGH DOWN A-advantage median 2.0, p75 4.0). Report the offline effect on call 000 and call 001
   rebuilt rows (hidden from cached features with your new W7 row): A-choices flipped to the twin in DOWN / LAND / UP /
   GROUND rows (call 000 has phase labels; for call 001 spot-check flipped rows visually), and any non-twin argmax changes.
4. If no usable detector exists, say so clearly with the best numbers you found.
${RULE_DETECTOR}
Write work/analysis/descent-detector/REPORT.md.`,
  },
  {
    name: 'landing-detector',
    prompt: `You are the 'landing-detector' investigator. Output folder: work/analysis/landing-detector/. ${COMMON}
Goal (a fallback to a pure descent detector): find a hand-buildable hidden unit that fires on (a) the LAST decision before
touchdown and/or the FIRST decision on the ground after a descent ('just landed': Mario at a support level in the newest
picture but higher in the older pictures of the input stack), but NOT on rising rows and NOT on rows where Mario has been
standing/running on the ground for 2+ decisions. With such a unit, a W9 column could make Mario release A for one decision
at touchdown so that the next decision's A press starts a real jump.
1. Use call 000 labels (work/analysis/jump-phase/labels.npz: phase, land; loc.npz: feet row y, screen x m) and conv features
   (work/cache/feat_000.npz; index c*49 + row*7 + col; cell row r covers picture rows 8r..8r+35, col c covers cols
   8c..8c+35). Define the target set precisely (LAND rows and first-GROUND-after-DOWN rows) and the must-not-fire sets
   (UP rows, especially ascent decisions 1-4; GROUND rows with >= 2 previous GROUND rows). Condition on Mario's screen
   position (near the scroll column) and on the support level (ground row 72 vs elevated platforms). Compute per-feature
   statistics (AUCs, means) per condition and look for channels/cells that respond to 'sprite arriving at the ground line
   from above' consistently.
2. Also test the 67 existing active units and simple hand sums of 2-3 of them for this target (round 1 reported the
   'stuck' units 349/367/322/432/137 switch on at the LAND row near tall pipes; is there anything general?).
3. If a usable signal exists, hand-assemble ONE unit following the rules below and report its firing in target vs
   must-not-fire rows (HIGH and LOW regimes), plus the offline effect of a release column (pairs 2->1, 4->3, 5->0, 7->6,
   9->8: +c twin, -c A-action) on call 000 and 001 rebuilt rows, and whether the NEXT decision after a released landing
   still chooses an A-action (needed for the immediate jump).
4. If nothing usable exists, say so with the best numbers.
${RULE_DETECTOR}
Write work/analysis/landing-detector/REPORT.md.`,
  },
  {
    name: 'pipe3-zone-v2',
    prompt: `You are the 'pipe3-zone-v2' analyst. Output folder: work/analysis/pipe3-zone-v2/. ${COMMON}
Data: call 001 (step 1 network work/try1.npz; trace log/calls/001/trace.npz, features work/cache/feat_001.npz) and, for
comparison, call 000. In call 001, 11 of 30 games end between x 600 and 760: eps 0, 1, 13, 19, 23 at the pipe-3 base
(x 722-724) and eps 2, 14, 17, 22, 25, 27 on the open ground before pipe 3 (x 675-699). Eps 2 and 17 got much further in
call 000 (1792 and 1410).
1. For each of the 11 games, reconstruct the passage from pipe 2 (x ~540) to the death: actions, x speed, A state (consecutive
   A decisions), Mario airborne or standing (look at montages), Goomba positions (the pipe-zone round-1 analyst has a Goomba
   finder: work/analysis/pipe-zone/goombas.py; adapt a copy to call 001), what killed him. For eps 2 and 17, find the first
   decision where call 001 diverged from call 000 and why (which edited weight changed that decision).
2. For the 5 base deaths: how many decisions between landing at the base and death, A state at landing, Goomba offset; would
   a release-then-press right after landing have saved him? For the 6 open-ground deaths: what decision error (jumping into
   the Goomba, walking into it, landing on it from a jump off pipe 2, braking with L+A) and what would have saved him.
3. Which hidden units are active at the critical decisions, with per-unit contributions to the gap between the chosen and
   the life-saving action(s). Are there units specific to 'Goomba close BEHIND Mario' or 'Goomba ahead on open ground'?
4. Propose at most 3 concrete hand edits (exact entries and sizes, with reasoning) targeting these deaths generally (any
   Goomba / any pipe base), and report their offline effect on calls 000 and 001 (argmax changes by regime, list changed rows
   with Qmax > 50, and A-button consequences: releases removed/added, presses removed/added).
Write work/analysis/pipe3-zone-v2/REPORT.md.`,
  },
  {
    name: 'pit1',
    prompt: `You are the 'pit1' analyst. Output folder: work/analysis/pit1/. ${COMMON}
Data: call 001 (network work/try1.npz; log/calls/001/trace.npz; work/cache/feat_001.npz) and call 000. The first pit is at
level x ~1104-1135 (two tiles). In call 001, eps 5, 6, 7, 16, 18 die there (x 1111-1132); several other games cross it
(find them: max_x > 1140). In call 000, ep 26 died there (A held from an in-air press at x 1007 until x 1110).
1. For every game that reaches x 1000 in call 001 (and call 000), extract the approach x 950-1150: actions, x speed, A state,
   airborne/standing (montages), where the take-off happened, outcome. Table: crossing vs death and the mechanism (A held
   from an earlier jump so no take-off possible; braking with L/L+A; take-off too late/early; random action).
2. Ep 6 in call 001 chooses L at x 1085, 1096, 1104 with Q ~95 while A is held after landing at ~1061-1073, then slides into
   the pit. Is this braking a learned response to the pit ahead? Which units drive L over R+B/R+A+B there?
3. Which hidden units fire specifically as the pit approaches (pit ahead within ~100 px)? Per-unit contributions to the
   chosen action vs R+A+B / R+B at the critical decisions, crossings vs deaths.
4. Propose at most 3 concrete hand edits (exact entries and sizes, with reasoning) that would make Mario cross pits more
   often in general (e.g. release A before the pit so the take-off can happen, never brake into the pit), and report their
   offline effect on calls 000 and 001 (argmax changes by regime, list changed rows with Qmax > 50, A-button consequences).
Write work/analysis/pit1/REPORT.md.`,
  },
  {
    name: 'late-zones',
    prompt: `You are the 'late-zones' analyst. Output folder: work/analysis/late-zones/. ${COMMON}
Data: call 001 (network work/try1.npz; log/calls/001/trace.npz; work/cache/feat_001.npz) and call 000. In call 001 games end
at: x 813-899 pipe-4 zone (eps 15, 20, 21, 28; ep 15 still retreats with L+A+B at the pipe-4 base, Q ~0-9); x 1232-1244
(eps 9, 11, 12, 24); x 1405-1430 second pit (eps 4, 8, 26); x 1513-1527 (eps 3, 10). Level 1-1 after the first pit has
brick/question-block rows with Goombas on and under them (~x 1230-1300), the second pit (~x 1376-1423), then more Goombas and
a Koopa (~x 1700) and staircases before the flag (x ~3160).
1. For each of these games: montages of the last ~15 decisions, actions, A state, airborne/standing, what killed him,
   and what would have saved him. Group the deaths into mechanisms.
2. Ep 15 at pipe 4: why does R+A+B not win there despite the step-1 bonus via unit 367? (unit 367 activation, the gap,
   which units push L+A+B).
3. Which hidden units are specific to these places/situations (Goomba on a brick row above/ahead, pit ahead, etc.)? Per-unit
   contributions at the critical decisions.
4. Propose at most 3 concrete hand edits (exact entries and sizes, with reasoning) that address these deaths in a general way,
   and report their offline effect on calls 000 and 001 (argmax changes by regime, list changed rows with Qmax > 50, A-button
   consequences).
Write work/analysis/late-zones/REPORT.md.`,
  },
]

const SCHEMA = {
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

phase('Investigate')
const results = (await parallel(INVESTIGATORS.map(v => () =>
  agent(v.prompt, { label: v.name, phase: 'Investigate', schema: SCHEMA }).then(r => ({ name: v.name, ...r }))))).filter(Boolean)
log(`${results.length}/5 analysts returned`)

phase('Synthesize')
const synth = await agent(`You are the round-2 synthesis analyst. Output: work/analysis/SYNTHESIS2.md. ${COMMON}
Read work/BRIEF.md (UPDATE section), work/analysis/SYNTHESIS.md (round 1), then every round-2 report:
${results.map(r => r.report_path).join(', ')}.
Structured summaries (JSON): ${JSON.stringify(results).slice(0, 60000)}
Produce work/analysis/SYNTHESIS2.md with:
1. Verdict on the detector question: is there a usable hand-built descent or landing detector? Re-check the key separation
   numbers yourself (load the proposed W7 row/bias .npy files, recompute firing by phase on call 000 and spot-check call 001).
2. Consolidated causes of the call-001 failures by cluster, and which proposed edits address which games.
3. A ranked list of candidate step-2 edits (exact array entries and sizes; each must be on top of the step-1 network
   work/try1.npz), each with mechanism, offline evidence (argmax changes by regime on calls 000 and 001, A-button
   consequences), expected gain, and generalization risk. Prefer general mechanisms over game-specific fixes. Check that
   combined edits do not conflict (re-run the offline effect of the combination).
4. Your recommended step 2 and what to watch in its trace.`, { label: 'synthesis2', phase: 'Synthesize', schema: {
  type: 'object',
  properties: {
    memo_path: { type: 'string' },
    summary: { type: 'string' },
    detector_verdict: { type: 'string' },
    ranked_edits: { type: 'array', items: { type: 'object', properties: {
      name: { type: 'string' }, change: { type: 'string' }, mechanism: { type: 'string' },
      evidence: { type: 'string' }, expected_gain: { type: 'string' }, risk: { type: 'string' } }, required: ['name', 'change'] } },
  },
  required: ['memo_path', 'summary', 'detector_verdict', 'ranked_edits'],
} })
return { results, synth }
