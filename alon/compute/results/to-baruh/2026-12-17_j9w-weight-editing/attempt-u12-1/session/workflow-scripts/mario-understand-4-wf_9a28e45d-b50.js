export const meta = {
  name: 'mario-understand-4',
  description: 'Round-4 analysis on calls 0-4: general landing detector (F2), far-level deaths, pit 1, step-3 side effects',
  phases: [
    { title: 'Analyse', detail: 'four parallel analysts; candidates built on step 3 (work/try3.npz) and replayed offline on calls 0-4' },
  ],
}

const SHARED = `You are helping hand-edit a small neural network that plays Super Mario Bros level 1-1. Working folder: <packet> (Git Bash path <packet>). Read README.md there first (task, network, game mechanics) and skim mario_tool.py (forward() is the exact computation).

HARD RULES (breaking any of these ruins the experiment):
- NEVER run mario_tool.py in any form (no baseline/score/step/status/tokens). Scoring calls are limited; only the lead runs them.
- Never create or modify files outside <packet>\\work\\ . Never modify base.npz, config.json, mario_tool.py or anything in log/. Put your files only under your own area folder (given below). Do not modify other areas' files (you may read and run them).
- Do not read any file outside <packet>. No internet. Do not install packages (numpy and torch only).
- No training of any kind: no gradients/autograd, no optimizers, no regression / least squares / fitting, no automated search over weight values (no sweeps that pick a value by an objective), and no detector rows built by fitting to labels (no class-mean differences, no linear discriminants, no learned masks). Allowed: statistics to understand the network; hand-designed edits whose form and size you justify from statistics (e.g. "the gap divided by the activation is at most X in the target states, so delta = Y covers them with margin"); thresholded copies of existing trained units placed in dead units (h_new = relu(pre_u - T) via 7.weight[d] = 7.weight[u], 7.bias[d] = 7.bias[u] - T, with a new 9.weight column); a copy of an existing unit's 7.weight row restricted by hand to a block of grid cells (zeroing the other cells' weights) when you can explain from the unit's own cell decomposition why that block carries the signal; and replaying a FEW hand-designed candidates offline (forward() on recorded observations) to measure which recorded decisions change.
- Run Python as: cd <packet> && <python> work/<path>.py ARGS . Write scripts with the Write tool. The Bash permission checker blocks heredocs, python -c one-liners, shell for-loops with variables, pipes into sed/head on some commands, and python launched after cd-ing elsewhere; write .py files, loop inside Python, and write long outputs to files in your area.

STATUS (same 30 fixed test games in every call: same random starts and the same random-action schedule per decision index; a call's games are identical to another call's games up to the first decision where the greedy actions differ):
- Scores: call 000 base 758.8; 001 step 1 (work/try1.npz) 848.9; 002 step 2 (work/try2.npz) 950.8; 003 trial try3a (step 2 + no Left at all) 834.3; 004 STEP 3 (work/try3.npz = log/steps/03/network.npz) 1020.6, median 1007.5, best 1794.
- Edits so far (all in work/try3.npz): step 1: E1 9.weight[2,367] += 0.20 (stuck unit 367 votes R+A; base waits end with a random release and a standing jump); C1 dead unit 0 = relu(pre153 - 12) -> R+A+B +0.35 (hold A in the air in the run-up to a tall pipe). Step 2 (thresholded copies): unit 7 = relu(pre367 - 6) -> R+A +0.35 (pipe-4 standing jumps); unit 1 = relu(pre189 - 20) -> R+B +0.5 (no far hop in the pit-2 run-up); unit 2 = relu(pre37 - 16.5) -> L,L+A,L+B,L+A+B -1.0 (no left at pit edges); unit 10 = relu(pre139 - 12) -> R+B (first-Goomba release at the landing after a high early hop; its fire depends on the ?-block flash phase, see critic report). Step 3: 9.weight[5,122] += 0.6 (Goomba-ahead unit 122 votes A, a jump without direction, at the post-pit-2 Goomba pair), 9.weight[3,10] = 10.0 (protects unit 10's release against 122's A vote), unit 4 = relu(pre230 - 31) -> L,L+A,L+B,L+A+B -2.0 (no left braking in the descent behind a tall pipe: pipe 3 / pipe 4). Dead units in use: 0, 1, 2, 4, 7, 10.
- Call-4 deaths (game: max x): first Goomba 0 7 8 27 29 (~298-313); gap 2-3 2 14 19 20 22 25 (679-722); gap 3-4 / pipe 4 15 21 23 28 (807-899); pit 1 1 5 12 13 (1116-1131); floating block group 6 9 (1232-1234); pit 2 11 16 26 (1433-1435; all three started by random actions: hops or slowing near the edge; step 2 and step 3 choose identically there); post-pit-2 pair 17 (1527); NEW: 4 and 24 at 1673-1674 (likely the Koopa at ~1690-1700), 3 10 18 at 1782-1794 (likely the Goomba pair at ~1800-1850).
- THE dominant root cause everywhere ('F2'): the network presses A while falling (position-triggered) and lands with A held, so the jump it wants at the landing cannot start (a jump needs A released for one decision before a press while standing). No unit or conv feature found so far separates rising from falling or tells whether A is held. Step 2's unit 10 (relu(pre139 - 12) -> R+B) is the only landing-release detector, and only for the first Goomba; the round-2/3 analyses found that unit 139's landing signal comes from two parts of its receptive field: a scene baseline from the ?-blocks/bricks (grid rows 0-4, cols 5-6, sensitive to the ?-block flash phase) and Mario's own cells (grid rows 5-6, cols 1-4) where the contribution was +1.3 / -2.3 / -4.4 / -4.6 at landings vs -6.4 one decision after a landing and -13.9 while rising at take-off+1 (work/analysis/g1/REPORT.md section 5, work/analysis/critic/REPORT.md section 5).

DATA AND TOOLS:
- log/calls/NNN/{result.json, trace.npz} for NNN = 000..004. trace.npz per decision: episode, step, x_before, q (12), action, random, hidden (512, float16), picture (newest 84x84 frame). Observation of row i = pictures of rows i-3..i of the same episode (consecutive steps).
- State tables: work/analysis/state/state_000.npz .. state_004.npz (Mario position, feet row, on_ground/airborne/ascending/descending/landing, can_jump, jump_start, a_held_prev, a_pref, camera ...); see work/analysis/state/README.md (less reliable beyond x 1300 and in front of hills).
- work/scripts/util.py: load_call(call), valid_rows, obs_for, qh(weights, obs) exact, features(weights, obs) (the 3136 conv features, index c*49 + row*7 + col), load_weights(path), base(), write_png/montage. The current network is load_weights('work/try3.npz'); build candidates on top of it.
- Reports with mechanisms, level maps, unit dictionaries and replay tools (read what you need): work/analysis/units/REPORT.md, stuck/report.md, pipes/REPORT.md, enemies/REPORT.md, pipezone/REPORT.md, pits/REPORT.md (pit geometry, jump lengths, air physics), late/REPORT.md (LEVEL MAP beyond x 900, Goomba timings), g1/REPORT.md, lateleft/REPORT.md, pairs/REPORT.md (Goomba detector in front of hills, geometry of a jump over a pair), gap23/REPORT.md, critic/REPORT.md (robustness probes: HUD swaps, camera shifts, flash phase). Replay tools on any candidate .npz: pairs/r01_replay.py FILE [REF] --brief (calls 0-3), gap23/g20_replay.py FILE (pipe-2 apex brakes must all be kept), late/l30_replay.py FILE [REF], g1/g10_replay.py FILE and g21_chain.py FILE, pipezone/p20_replay.py FILE. Many cover only calls 0-3: extend to call 4 with your own scripts.
- Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up. A-holding: 2,4,5,7,9. One decision = 4 frames. Random actions replace 5% of decisions (part of the test). The final score uses UNSEEN games (different random starts and schedules): edits must work by mechanism, not by fitting these 30 games.

DELIVERABLE: a detailed markdown report in your area (numbers, scripts used, pictures checked), plus candidate edits saved as full weight files (float32, all arrays, built on work/try3.npz; protected arrays bit-identical to base.npz) named cand_<name>.npz in your area, each replayed offline on the recorded observations of calls 0-4 against the step-3 network (decisions changed by zone, A-hold->release and release->A flips, Left flips, the step-1/2/3 pivots kept or not, the pipe-2 apex brakes kept (gap23/g20_replay.py), and for each game of call 4 the first changed decision). Prefer small, mechanism-based edits; say honestly when something is bad luck rather than a fixable flaw.`

const SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    findings: { type: 'array', items: { type: 'object', properties: {
      claim: { type: 'string' }, evidence: { type: 'string' }, confidence: { type: 'string', enum: ['high', 'medium', 'low'] } },
      required: ['claim', 'evidence', 'confidence'] } },
    candidate_edits: { type: 'array', items: { type: 'object', properties: {
      name: { type: 'string' }, file: { type: 'string' }, change: { type: 'string' }, mechanism: { type: 'string' },
      expected_effect: { type: 'string' }, offline_effect: { type: 'string' }, risks: { type: 'string' },
      recommendation: { type: 'string', enum: ['strong', 'moderate', 'weak', 'do-not-use'] } },
      required: ['name', 'change', 'mechanism', 'expected_effect', 'offline_effect', 'risks', 'recommendation'] } },
    report_path: { type: 'string' },
  },
  required: ['summary', 'findings', 'candidate_edits', 'report_path'],
}

const ANALYSTS = [
  { key: 'landing', units: '3, 5, 6', task: `YOUR AREA: work/analysis/landing/
QUESTION: Can a general 'just landed' detector be built from existing trained units (thresholded and/or spatially restricted copies), so that the network releases A once at a landing (fixing F2 anywhere in the level) without delaying the landing-frame take-offs that matter (e.g. the jump at the gap-2-3 touchdown after the pipe-2 apex brake, the first-Goomba take-offs from a landing frame)?
Cover: (1) label every landing in calls 0-4 from the state tables (landing frame, A held or released before it, what the network chose at the landing and the next decision, whether a jump was wanted (a_pref) and whether F2 cost the game), and every landing-frame take-off; (2) decompose unit 139 (and any other unit you find with a landing transient: scan all 67 live units' cell contributions at landings vs one decision after vs rising k1 vs running on the ground) into its 7x7 grid-cell contributions; build hand-restricted copies (e.g. only Mario's cells) and measure their separation on ALL landing vs non-landing states of all zones (not only the first Goomba), including robustness probes (HUD digits, 1-column camera shifts; see critic/REPORT.md); (3) design 1-2 candidates: a landing unit pushing R+B (release) with a size that keeps strong take-offs (high a_pref) and releases the weak-to-moderate A-held landings, justify the size from the recorded gaps; replay on calls 0-4 against step 3: count F2 landings released, landing-frame take-offs delayed (where, and is any delay fatal, e.g. at the gap-2-3 touchdown), pipe-2 apex brakes kept, and the first changed decision per game. Be honest if no clean landing signal exists.` },
  { key: 'far', units: '8, 9, 11', task: `YOUR AREA: work/analysis/far/
QUESTION: What kills Mario beyond the post-pit-2 Goomba pair (x > 1560): call 4 games 4 and 24 at 1673-1674, games 3 10 18 at 1782-1794; call 2 game 21 at 1659 and game 24 at 1953; call 0 game 2 at 1792 (F2). Is any of it fixable by a principled edit?
Cover: (1) extend the level map (late/REPORT.md section 2) beyond x 1560 from the pictures of calls 2 and 4: blocks, the Koopa (~1690-1700) and its behaviour, Goomba pairs (~1800-1850), anything else up to x ~2000; (2) every arrival in calls 0-4: mechanism of each death (F2, no jump, landing on an enemy, Koopa shell...), pivotal decisions with Q gaps, random involvement; what step 3's unit-122 -> A vote did there (did it fire? help or hurt?); (3) handles (units or thresholded copies active in these situations but not elsewhere) and 1-2 candidates built on work/try3.npz if justified, replayed on calls 0-4 against step 3. Few examples exist, so be explicit about uncertainty.` },
  { key: 'pit1', units: '12, 13', task: `YOUR AREA: work/analysis/pit1/
QUESTION: Pit 1 (gap x 1104-1136) killed 4 games in call 4 (1 5 12 13) and 3 in call 2. Classify every pit-1 approach in calls 0-4 (pits/REPORT.md has calls 0-1 and the geometry/jump table): landing after pipe 4 (x and speed), the coin-flip hop at x 957-985, A pressed while falling, A held at landing, Left at the edge, random actions; then decide whether any principled edit helps, e.g. (a) a handle for 'just landed after the pipe-4 jump' (landing at x ~950-990) that suppresses the coin-flip hop (pushes R+B), like step 2's unit 1 does for pit 2, so that Mario runs with A released to the network's own long-jump take-off at d 71-101; (b) left steering at the pit-1 edge (pre37 only 11.7-13.9 there, below unit 2's threshold). Build 1-2 candidates on work/try3.npz if justified and replay on calls 0-4 against step 3 (pit-1 take-offs must not be cut; the network's long jump from d 71-101 cleared pit 1 in all uncut cases).` },
  { key: 'critic2', units: '14, 16', task: `YOUR AREA: work/analysis/critic2/
QUESTION: Adversarially review step 3 using call 4 (its own play) and calls 0-3: did the two step-3 edits act as designed and did they cause harm? (a) The unit-122 -> A vote: where did it fire in call 4 (all zones), which decisions did it decide, how many A presses while falling (F2 risk) did it cause and did any lead to a death (e.g. gap 3-4 descents, pit 1, first Goomba), and did it produce the intended jumps at the post-pit-2 pair (games 10 and others)? (b) The unit-4 Left veto (relu(pre230 - 31)): where did it fire, did gap-3-4 crossings improve (call 4 vs call 2: deaths in 736-898 went from 7 to 4) and did it ever fire before pipe 3? (c) The unit-10 protection (R+B 10.0): any misfire? (d) Compare per-game first divergences between call 2 and call 4 and attribute each to an edit; classify the losses (games 6, 11, 13, 21, 24, 26) as systematic harm or chance. Recommend reverting or resizing anything that is systematically harmful, with statistics, and build the corrected candidate on work/try3.npz if you recommend one.` },
]

phase('Analyse')
const results = await parallel(ANALYSTS.map(a => () =>
  agent(`${SHARED}

Dead units reserved for any new units you design: ${a.units}.

${a.task}

Write your report (report_path) and return the structured summary.`,
    { label: `analyse:${a.key}`, phase: 'Analyse', schema: SCHEMA })
    .then(r => ({ key: a.key, ...r }), e => ({ key: a.key, error: String(e) }))))
return results.filter(Boolean)
