export const meta = {
  name: 'mario-understand-2',
  description: 'Round-2 analysis on calls 0 and 1: pits, late-level enemies, pipe-zone residuals, first Goomba',
  phases: [
    { title: 'Analyse', detail: 'four parallel analysts on calls 0 and 1, candidate edits replayed offline vs the step-1 network' },
  ],
}

const SHARED = `You are helping hand-edit a small neural network that plays Super Mario Bros level 1-1. Working folder: <packet> (Git Bash path <packet>). Read README.md there first (task, network, game mechanics) and skim mario_tool.py (forward() is the exact computation).

HARD RULES (breaking any of these ruins the experiment):
- NEVER run mario_tool.py in any form (no baseline/score/step/status/tokens). Scoring calls are limited; only the lead runs them.
- Never create or modify files outside <packet>\\work\\ . Never modify base.npz, config.json, mario_tool.py or anything in log/. Put your files only under your own area folder (given below). Do not modify other areas' files (you may read and run them).
- Do not read any file outside <packet>. No internet. Do not install packages (numpy and torch only).
- No training of any kind: no gradients/autograd, no optimizers, no regression / least squares / fitting, no automated search over weight values (no sweeps that pick a value by an objective), and no detector rows built by fitting to labels. Allowed: statistics to understand the network; hand-designed edits whose form and size you justify from statistics (e.g. "the gap divided by the activation is at most X in the target states, so delta = Y covers them"); thresholded copies of existing trained units placed in dead units (like C1 below); and replaying a FEW hand-designed candidates offline (forward() on recorded observations) to measure which recorded decisions change.
- Run Python as: cd <packet> && <python> work/<path>.py ARGS . Write scripts with the Write tool. The Bash permission checker blocks heredocs, python -c one-liners with some patterns, shell for-loops with variables, and python launched after cd-ing elsewhere; so write .py files and loop inside Python.

STATUS:
- Call 000 = baseline network (base.npz): score 758.8. Call 001 = STEP 1 network = work/try1.npz (identical to log/steps/01/network.npz): score 848.9, median 824.5, 0/30 finished, every game died (no time limits).
- Step 1 edits (relative to base.npz): E1 9.weight[2,367] += 0.20 (stuck unit 367 votes R+A, so a Mario stuck at a tall-pipe base pushes right holding A and the first random release gives a standing jump that the network then holds); C1 dead unit 0 := relu(pre153 - 12) via 7.weight[0,:] = 7.weight[153,:], 7.bias[0] = 7.bias[153]-12, and 9.weight[:,0] = 0 except 9.weight[4,0] = 0.35 (holds A/R+A+B when airborne in the run-up to a tall pipe).
- Per-game max x, call 0 -> call 1 (same 30 fixed games: same random starts and same random-action schedule per decision index):
  ep0 305->305, 1 722->1125, 2 1792->679, 3 722->1435, 4 722->898, 5 899->1518, 6 686->1434, 7 312->312, 8 309->309, 9 1244->1244, 10 800->1242, 11 310->310, 12 1231->722, 13 723->1242, 14 683->683, 15 722->838, 16 310->310, 17 1410->1119, 18 864->861, 19 722->722, 20 890->697, 21 898->898, 22 722->695, 23 723->887, 24 898->1435, 25 681->681, 26 1122->1434, 27 308->308, 28 721->811, 29 313->313.
- Call-1 death clusters: first Goomba x 305-313 (7 games: 0 7 8 11 16 27 29, unchanged), pipe 2-3 zone 679-722 (2 12 14 19 20 22 25), pipe 3-4 zone 811-898 (4 15 18 21 23 28), pit 1 ~1119-1125 (1 17), Goomba on the floating brick/?-block group ~1242 (9 10 13), pit 2 ~1434 (3 6 24 26; the jump before the pit was cut/slowed by noop / A-without-right choices with tiny Q gaps; Q stays ~80 to the end, so the network does not see the pit), 1518 (5).

DATA AND TOOLS:
- log/calls/NNN/{result.json, trace.npz} for NNN = 000 and 001. trace.npz per decision: episode, step, x_before, q (12), action, random, hidden (512, float16), picture (newest 84x84 frame). Observation of row i = pictures of rows i-3..i of the same episode (consecutive steps).
- State tables (per decision: Mario position, on_ground/airborne/ascending/descending, can_jump, jump_start, a_held_prev, a_pref, camera, ...): work/analysis/state/state_000.npz and state_001.npz; read work/analysis/state/README.md for the columns and their reliability (reliability is lower beyond x 1300 where few pictures exist; for call 1 more episodes reach there).
- work/scripts/util.py: load_call(call), valid_rows, obs_for, qh(weights, obs) exact, features(weights, obs), load_weights(path), base(), write_png/montage. NOTE: base() is the ORIGINAL network; the current network is load_weights('work/try1.npz'). Candidate edits must be built on top of work/try1.npz.
- Round-1 reports (read the ones relevant to you; they contain mechanisms, unit dictionaries and tools): work/analysis/units/REPORT.md (unit families, sensitivity, dead units), work/analysis/stuck/report.md, work/analysis/pipes/REPORT.md, work/analysis/enemies/REPORT.md. Useful tools: work/analysis/pipes/replay.py CALL FILE.npz (category replay incl. G1 and pipe pivots; it compares a candidate with base.npz, so to compare with step 1 run it for both work/try1.npz and your candidate), work/analysis/enemies/replay.py --npz FILE (G1 categories), work/analysis/pipes/jumps.py CALL, arrival_traj.py CALL BX, work/analysis/enemies/ep_dump.py, enemy_table.py (object detector; check whether it needs a CALL argument), work/scripts/episode.py / lastn.py / show.py CALL ... (show.py renders frames to work/img; write your own images to your area instead).
- Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up. A-holding: 2,4,5,7,9. A jump starts only when A goes from released to pressed while Mario stands on something; one decision without A is needed after landing. Holding A longer = higher jump (up to ~6-7 decisions); faster run-up = higher and longer jump. One decision = 4 frames. Random actions replace 5% of decisions (part of the test; the final score uses unseen games with different random starts and schedules, so edits must work by mechanism, not by fitting these 30 games).
- Key known representational limits (round 1): only 67 of 512 hidden units are ever active (the other 445 are dead and can host new thresholded-copy units); no unit or conv feature separates rising from falling, or tells whether A is held; the network presses A while falling (position-triggered) and then lands with A held (the 'F2' failure, involved in most deaths).
- Dead units reserved for your new units (do not use others): given in your task. Unit 0 is taken by C1.

DELIVERABLE: a detailed markdown report in your area (numbers, scripts used, pictures checked), plus candidate edits saved as full weight files (float32, all arrays, built on work/try1.npz; protected arrays bit-identical) named cand_<name>.npz in your area, each replayed offline on BOTH calls' recorded observations against the step-1 network (report: decisions changed by situation, A-hold->release flips, which pivotal decisions flip, collateral). Prefer small, mechanism-based edits; say honestly when something looks like bad luck rather than a fixable policy flaw.`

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
  { key: 'pits', units: '1, 2, 3', task: `YOUR AREA: work/analysis/pits/
QUESTION: Why does Mario fall into pit 1 (x ~1104-1135) and pit 2 (x ~1376-1423, deaths reported at 1119-1125 and 1434-1435), and what principled edit makes pit jumps succeed?
Cover every pit approach in calls 0 and 1 (successes and failures): take-off position relative to the edge, run-up speed, decisions A was held, whether Right was held in the air (A alone, noop, left actions kill forward speed), random actions involved, the Q-values and gaps of the pivotal decisions, and pictures (check where the pit edges are; establish the pit geometry in level x). Which hidden units are active approaching/over a pit, and is there a clean handle (an existing unit, or a thresholded copy of one, active over/near pits but not elsewhere) to push R+A+B / R+B (keep moving right, keep A during the ascent) there? Consider the F2 risk (A held at landing beyond the pit) and the jump-start requirement. Also say what happens beyond pit 2 if any game got there.` },
  { key: 'late', units: '4, 5, 6', task: `YOUR AREA: work/analysis/late/
QUESTION: What kills Mario beyond pit 1 other than the pits: the Goomba(s) on the floating brick/?-block group around x 1232-1280 (deaths at 1242-1244 in games 9, 10, 13 of call 1; 1231 and 1244 in call 0), game 5's death at 1518 in call 1, game 2's death at 1792 in call 0, and anything else reached; and is any of it fixable by a principled edit?
Map the level layout beyond x 1000 from the pictures (blocks, pits, enemies and where they move; write a short level map with level-x coordinates into your report, it will be used by others). For each death: mechanism, pivotal decisions, random involvement, whether the network 'sees' the danger (Q, a_pref, enemy erasure test if useful). Look for handles (units active in these situations) and propose edits if justified.` },
  { key: 'pipezone', units: '7, 8, 9', task: `YOUR AREA: work/analysis/pipezone/
QUESTION: How did the step-1 edits play out in the pipe zone (x 430-950), what still fails there, and why did games 2 (1792->679), 12 (1231->722), 17 (1410->1119) and 20 (890->697) lose ground?
Cover: (1) for call 1, did E1 work as intended (Mario pushing right at a base holding A; how long the waits for a random release were; did base jumps clear; did anyone back off left)? Did C1 hold A in the run-up jumps (compare the pivotal decisions with call 0)? (2) classify every call-1 game ending in x 600-950 (deaths at 679-722 and 811-898): F1 (A released early in a jump), F2 (landed with A held), bouncing Goomba at a base, walking off the pipe-2 top, landing on a Goomba, etc., with pictures; (3) for each of the four losing games, find the first decision where call 1 diverged from call 0 and whether the divergence was caused by E1/C1 in a way that is systematically harmful (would hurt unseen games too) or just a different but equally plausible trajectory (chance); (4) propose principled fixes for the remaining pipe-zone failures (e.g. at a base with a live Goomba approaching; walking off the pipe-2 top with A held), each replayed offline on both calls against the step-1 network.` },
  { key: 'g1', units: '10, 11, 12', task: `YOUR AREA: work/analysis/g1/
QUESTION: Find a principled, narrow edit that reduces the 7 first-Goomba deaths (games 0 7 8 11 16 27 29, identical in calls 0 and 1; x 305-313), without hurting the 23 passing games or jumps elsewhere.
Round 1 (work/analysis/enemies/REPORT.md, pipes/REPORT.md, units/REPORT.md) found: all passing games take off from the ground with A released at x 241-254 and hold A ~6 decisions; in 6 of 7 deaths Mario reaches the take-off zone still in the air from an earlier marginal 'hop' at x 80-200 (aPref near 0), the network presses A while falling (position-triggered), lands at x 246-275 with A held, keeps holding, and walks into the Goomba; 3 deaths involve random actions. Candidate ideas to examine (not limited to): (a) suppress the useless early hops on open ground at x 80-200 using units specific to that region (e.g. 213, 20, 181, the start-screen family M, or a thresholded copy of one) pushing R+B (run without A); the round-1 unit-89 edit worked in replay but removed ~25% of all jump starts elsewhere, too broad; (b) make the network release A while falling at x 234-270 and press at the landing, if any unit or thresholded copy can gate it without breaking the take-off at 241-254 and the rising holds; (c) anything else principled. For each candidate, show the first changed decision in each of the 7 death games and in the passing games, and the collateral elsewhere (jump starts removed, holds cut), on both calls. Remember the start of each game differs by 0-30 random actions, so position-keyed behaviour must hold for any arrival phase, not just these 7 games.` },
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
