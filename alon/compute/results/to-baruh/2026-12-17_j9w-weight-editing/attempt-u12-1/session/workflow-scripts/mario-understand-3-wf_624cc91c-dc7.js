export const meta = {
  name: 'mario-understand-3',
  description: 'Round-3 analysis on calls 0-3: late-level no-left, Goomba-pair jump reflex, gap 2-3, robustness critic',
  phases: [
    { title: 'Analyse', detail: 'four parallel analysts; candidates built on step 2 (work/try2.npz) and replayed offline on calls 0-3' },
  ],
}

const SHARED = `You are helping hand-edit a small neural network that plays Super Mario Bros level 1-1. Working folder: <packet> (Git Bash path <packet>). Read README.md there first (task, network, game mechanics) and skim mario_tool.py (forward() is the exact computation).

HARD RULES (breaking any of these ruins the experiment):
- NEVER run mario_tool.py in any form (no baseline/score/step/status/tokens). Scoring calls are limited; only the lead runs them.
- Never create or modify files outside <packet>\\work\\ . Never modify base.npz, config.json, mario_tool.py or anything in log/. Put your files only under your own area folder (given below). Do not modify other areas' files (you may read and run them).
- Do not read any file outside <packet>. No internet. Do not install packages (numpy and torch only).
- No training of any kind: no gradients/autograd, no optimizers, no regression / least squares / fitting, no automated search over weight values (no sweeps that pick a value by an objective), and no detector rows built by fitting to labels. Allowed: statistics to understand the network; hand-designed edits whose form and size you justify from statistics (e.g. "the gap divided by the activation is at most X in the target states, so delta = Y covers them with margin"); thresholded copies of existing trained units placed in dead units (h_new = relu(pre_u - T) via 7.weight[d] = 7.weight[u], 7.bias[d] = 7.bias[u] - T, with a new 9.weight column); and replaying a FEW hand-designed candidates offline (forward() on recorded observations) to measure which recorded decisions change.
- Run Python as: cd <packet> && <python> work/<path>.py ARGS . Write scripts with the Write tool. The Bash permission checker blocks heredocs, python -c one-liners, shell for-loops with variables, and python launched after cd-ing elsewhere; so write .py files and loop inside Python.

STATUS (same 30 fixed test games in every call: same random starts and the same random-action schedule per decision index):
- Call 000 = base.npz: score 758.8. Call 001 = step 1 (work/try1.npz): 848.9. Call 002 = STEP 2 (work/try2.npz = log/steps/02/network.npz): 950.8, median 859, best 1953. Call 003 = TRIAL work/try3a.npz = step 2 + 'never steer left' (9.bias of actions 6-9 lowered by 5.0): 834.3 (rejected).
- Step-1 edits: E1 9.weight[2,367] += 0.20 (stuck unit 367 votes R+A: Mario at a tall-pipe base pushes right holding A, the first random release gives a standing jump which the network holds); C1 dead unit 0 := relu(pre153 - 12), pushes R+A+B +0.35 (holds A when airborne in the run-up to a tall pipe).
- Step-2 edits (thresholded copies in dead units): unit 7 = relu(pre367 - 6) -> R+A +0.35 (pipe-4 standing jumps, no back-off from a base); unit 1 = relu(pre189 - 20) -> R+B +0.5 (outer pit-2 run-up: no far hop, arrive at the edge with A released); unit 2 = relu(pre37 - 16.5) -> L, L+A, L+B, L+A+B -1.0 (no left steering at pit edges); unit 10 = relu(pre139 - 12) -> R+B +2.0 (first Goomba: release A at the landing after a high early hop). In call 2 they worked as designed: first-Goomba games 11 and 16 survived, pit 2 was crossed by games 6, 24, 26, pipe-4 base jumps cleared.
- Call 2 deaths by zone (game: max x): first Goomba 0 7 8 27 29 (~305-313); gap between pipes 2 and 3 (x 679-722): 2 14 19 20 22 25; gap 3-4 / pipe 4 (811-898): 4 12 15 16 18 23 28; pit 1 (1115-1126): 1 5 17; Goomba on the floating brick/?-block group (1242-1247): 3 9 13; Goomba PAIR after pit 2 (1522-1527): 6 10 11 26 (Mario was running on the ground with A RELEASED, choosing R+B / noop, and never jumped); further: 21 (1659), 24 (1953).
- Call 3 (no left at all): about 16 games died in gap 2-3 at x 675-722 (vs 6 in call 2): without left steering, the long running jump over pipe 2 (take-off ~537-597, R+A+B held) flies at full speed into the bouncing gap-2-3 Goomba at x ~670-680; with left, the network brakes in the air (L+A) there. BUT beyond pipe 4 the no-left network did much better: nearly every game that got there passed pit 1, the floating block group and pit 2, and 6 games (0 2 6 13 15 23) reached the post-pit-2 Goomba pair (deaths 1521-1528). Also first-Goomba changes (0 and 27 survived; 12 and 28 newly died there).
- In call 2, 15 of 30 deaths had a greedy left action in the last 10 decisions (L+A in the air in gap 3-4: games 12 15 28; at pit 1: 1 5 17; at the block group: 3 9 13).

DATA AND TOOLS:
- log/calls/NNN/{result.json, trace.npz} for NNN = 000..003. trace.npz per decision: episode, step, x_before, q (12), action, random, hidden (512, float16), picture (newest 84x84 frame). Observation of row i = pictures of rows i-3..i of the same episode (consecutive steps).
- State tables: work/analysis/state/state_000.npz .. state_003.npz (Mario position, on_ground/airborne/ascending/descending, can_jump, jump_start, a_held_prev, a_pref, camera, ...); see work/analysis/state/README.md (reliability lower beyond x 1300).
- work/scripts/util.py: load_call(call), valid_rows, obs_for, qh(weights, obs) exact, features(weights, obs), load_weights(path), base(), write_png/montage. base() is the ORIGINAL network; the current network is load_weights('work/try2.npz'). Build candidates on top of work/try2.npz.
- Earlier reports (read what is relevant; they contain mechanisms, level maps, unit dictionaries and tools): work/analysis/units/REPORT.md (unit families, sensitivity), stuck/report.md, pipes/REPORT.md, enemies/REPORT.md, pipezone/REPORT.md, pits/REPORT.md (pit geometry, jump lengths, air physics: only Left slows Mario in the air), late/REPORT.md (LEVEL MAP beyond x 900 incl. Goomba timings; mid-block coin flip), g1/REPORT.md.
- Replay tools you can run on any candidate .npz: work/analysis/pipezone/p20_replay.py FILE (vs step 1, calls 0-1, pipe-zone situations and pivots), work/analysis/late/l30_replay.py FILE [REF] (late pivots), work/analysis/g1/g10_replay.py FILE and g21_chain.py FILE (first Goomba), work/analysis/pits/replay.py P2BOTH --npz FILE (pit zones), work/analysis/pipes/replay.py CALL FILE (vs base). Several of these only cover calls 0-1; extend to calls 2-3 with your own scripts where needed.
- Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up. A-holding: 2,4,5,7,9. A jump starts only when A goes from released to pressed while Mario stands on something; one decision without A is needed after landing. Random actions replace 5% of decisions (part of the test). The final score uses UNSEEN games (different random starts and schedules): edits must work by mechanism, not by fitting these 30 games.
- Known limits: only 67 of 512 hidden units are live (the rest are dead and can host thresholded copies); no unit or conv feature separates rising from falling or tells whether A is held (the 'F2' failure: A pressed while falling, landing with A held); the network barely sees enemies; dead units already used: 0, 1, 2, 7, 10.

DELIVERABLE: a detailed markdown report in your area (numbers, scripts used, pictures checked), plus candidate edits saved as full weight files (float32, all arrays, built on work/try2.npz; protected arrays bit-identical to base.npz) named cand_<name>.npz in your area, each replayed offline on the recorded observations of calls 0, 1, 2 and 3 against the step-2 network (report: decisions changed by situation/zone, A-hold->release flips, left->non-left flips, pivotal decisions, collateral, and for each game the first changed decision). Prefer small, mechanism-based edits; say honestly when something looks like bad luck rather than a fixable flaw.`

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
  { key: 'lateleft', units: '3, 4, 5', task: `YOUR AREA: work/analysis/lateleft/
QUESTION: Left steering helps in the gap between pipes 2 and 3 (call 3) but hurts in the late level (x > ~950: pit 1, the floating block group, pit 2, the post-pit-2 Goombas). Design a principled 'no left in the late level' edit that is silent before pipe 4.
Cover: (1) quantify, in calls 0-3, where greedy left actions occur (x zone, air/ground, which left action, margin over the best non-left action) and their consequences (speed loss, F2 at landing, deaths), especially comparing the late level of call 2 (with left) and call 3 (without left): which late deaths in call 2 involved left, and did the corresponding call-3 games pass those places? (2) find a handle that is active in the late-level states where left is chosen and silent at x < 950 (an existing unit, or a thresholded copy of one; several copies are allowed if each is justified; check the step-2 EDGE unit 2 too). Check activation distributions in both regions on all four calls. (3) build 1-2 candidates on work/try2.npz, replay them on calls 0-3 against step 2, list the first changed decision of every game, and show that nothing changes before x 950 (or quantify what does).` },
  { key: 'pairs', units: '6, 8, 9', task: `YOUR AREA: work/analysis/pairs/
QUESTION: Mario runs into Goomba PAIRS on open ground with A released and never jumps: after pit 2 (pair walking left at ~1510-1560; 4 deaths in call 2: games 6 10 11 26; 6 in call 3: 0 2 6 13 15 23), between pipes 3 and 4 (games 15 28 in calls 1-2), and possibly at x ~1800 (call 0 game 2). Find a principled 'jump over the approaching Goomba pair' edit.
Cover: (1) every arrival at the post-pit-2 pair in calls 0-3 (and the gap-3-4 pair): Mario's speed, A state, distance to the first Goomba per decision, what the network chose and the Q gaps; the one success in call 0 (game 2: a random R+A+B at x 1499 cleared both); geometry: from which distance, at full speed, does a jump with a full hold (or a 2-4 decision hold) clear both Goombas walking left at ~2.5 px/decision without landing on them or hitting the mid-height brick at 1504-1519 (see late/REPORT.md level map); (2) hidden units that respond when the pair approaches on the ground in that zone (activation vs distance; compare with the same units elsewhere, e.g. the first Goomba take-off, pipe run-ups), and whether a thresholded copy gives a clean 'Goomba pair N-M px ahead, Mario on the ground' trigger; (3) the F2 risk: the trigger must not press A while Mario is falling into that zone; (4) build 1-2 candidates (push R+A+B or R+A in the trigger state) on work/try2.npz, replay on calls 0-3 against step 2, show first changed decisions per game and collateral elsewhere.` },
  { key: 'gap23', units: '11, 12, 13', task: `YOUR AREA: work/analysis/gap23/
QUESTION: The gap between pipes 2 and 3 (x ~640-722) with the bouncing Goomba is the biggest remaining killer (6 games in call 2; ~16 in call 3 without left). What exactly decides survival there, what role do left actions play (call 2 vs call 3), and is any principled edit possible?
Cover: (1) every traversal of gap 2-3 in calls 1-3: the route (long running jump over pipe 2 from the ground; landing on the pipe-2 top then walking off or jumping; standing jump from the pipe-2 base), where/when Mario lands relative to the Goomba (track it), A state at landing, actions in the air (left braking), take-off for pipe 3, outcome; (2) in call 3, why the full-speed long jump over pipe 2 lands on the Goomba (timing/geometry), and which call-2 behaviour avoided it (braking with L+A in the air? landing on the pipe-2 top?); (3) the Goomba's bounce timing relative to Mario's arrival (is there a safe route for any phase, e.g. landing on the pipe-2 top and jumping from its right edge over the gap and pipe 3 directly, which needs ~96 px horizontal and starts 48 px high); (4) hidden units that could gate a better behaviour (e.g. a landing-on-pipe-2-top transient, airborne-over-pipe-2 units) and 1-2 candidates built on work/try2.npz, replayed on calls 0-3 against step 2 with first changed decisions per game. Be honest if this zone is mostly a lottery given the network's enemy blindness.` },
  { key: 'critic', units: '14, 16', task: `YOUR AREA: work/analysis/critic/
QUESTION: Adversarially review the robustness of the current edits (step 1: E1, C1 in unit 0; step 2: units 7, 1, 2, 10) for UNSEEN games: different random starts (0-30 random actions) and different random-action schedules change Mario's phase, speed and the camera alignment. Could any thresholded unit fire where it should not, or fail to fire where it should, in plausible unseen states? Are any thresholds dangerously close to the recorded maxima (e.g. unit 2 = relu(pre37 - 16.5) where the maximum of pre37 outside the pit zones was 16.33; unit 10 = relu(pre139 - 12) with targets 13.3-14.0 and non-targets up to 11.66)?
Method suggestions: (1) for each copy unit, the distribution of its source pre-activation in all recorded rows of calls 0-3 by zone, the margin between the threshold and the nearest unwanted rows, and how often it fired in calls 2-3 and with what effect; (2) robustness probes on recorded observations: shift all 4 frames by -1..+1 picture columns / rows (the late analyst did a shift test in work/analysis/late/l19_shift_test.py), small brightness changes, or swap the order of the older frames, and measure whether the copy units' firing and the decisions they flip change; (3) look specifically for states in calls 2-3 where a new unit fired and the outcome was bad (e.g. game 5 changed on the ?-brick row by unit 1 in call 2 and then died at pit 1; game 3 re-rolled at the pipe-4 base). Recommend concrete safer variants (threshold/size) only with justification from statistics, build them as candidates on work/try2.npz if you recommend any, and say clearly which current edits look robust.` },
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
