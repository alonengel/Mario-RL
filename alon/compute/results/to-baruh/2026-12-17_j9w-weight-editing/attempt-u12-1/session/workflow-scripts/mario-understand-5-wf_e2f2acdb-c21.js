export const meta = {
  name: 'mario-understand-5',
  description: 'Round-5 analysis on calls 0-5: step-4 critic, post-pit-2 pair arrivals, Koopa/far level, gap 2-3 upstream levers',
  phases: [
    { title: 'Analyse', detail: 'four parallel analysts; candidates built on step 4 (work/try4.npz) and replayed offline on calls 0-5' },
  ],
}

const SHARED = `You are helping hand-edit a small neural network that plays Super Mario Bros level 1-1. Working folder: <packet> (Git Bash path <packet>). Read README.md there first (task, network, game mechanics) and skim mario_tool.py (forward() is the exact computation).

HARD RULES (breaking any of these ruins the experiment):
- NEVER run mario_tool.py in any form (no baseline/score/step/status/tokens). Scoring calls are limited; only the lead runs them.
- Never create or modify files outside <packet>\\work\\ . Never modify base.npz, config.json, mario_tool.py or anything in log/. Put your files only under your own area folder (given below). Do not modify other areas' files (you may read and run them).
- Do not read any file outside <packet>. No internet. Do not install packages (numpy and torch only).
- No training of any kind: no gradients/autograd, no optimizers, no regression / least squares / fitting, no automated search over weight values (no sweeps that pick a value by an objective), and no detector rows built by fitting to labels (no class-mean differences, discriminants or learned masks). Allowed: statistics to understand the network; hand-designed edits whose form and size you justify from statistics; thresholded copies of existing trained units in dead units (h = relu(pre_u - T) via 7.weight[d] = 7.weight[u], 7.bias[d] = 7.bias[u] - T, with a new 9.weight column); capped ramps made of two such copies (as in step 4's units 5/6); and replaying a FEW hand-designed candidates offline (forward() on recorded observations) to measure which recorded decisions change.
- Run Python as: cd <packet> && <python> work/<path>.py ARGS . Write scripts with the Write tool. The Bash permission checker blocks heredocs, python -c one-liners, shell loops with variables, pipes into sed/head, and python launched after cd-ing elsewhere; write .py files, loop inside Python, and write long outputs to files in your area.

STATUS (same 30 fixed test games in every call: same random starts and the same random-action schedule per decision index; two calls' games are identical up to the first decision where the greedy actions differ):
- Scores: call 000 base 758.8; 001 step 1 848.9; 002 step 2 950.8; 003 trial (no Left) 834.3; 004 step 3 1020.6; 005 STEP 4 (work/try4.npz = log/steps/04/network.npz) 1167.4, median 1269, best 1965.
- Edits so far (all in work/try4.npz; dead units in use 0 1 2 4 5 6 7 10 12): step 1 E1 9.weight[2,367] += 0.2; C1 unit 0 = relu(pre153-12) -> R+A+B +0.35. Step 2: unit 7 = relu(pre367-6) -> R+A +0.35; unit 1 = relu(pre189-20) -> R+B +0.5; unit 2 = relu(pre37-16.5) -> Left -1.0; unit 10 = relu(pre139-12) -> R+B (now 10.0). Step 3: 9.weight[5,122] += 0.6 (Goomba-ahead unit 122 votes A, a jump without direction); unit 4 = relu(pre230-31) -> Left -2.0. Step 4: unit 12 = relu(pre227-16) -> Left -3.0 (no braking on/over a tall pipe; fixed the pit-1 'brake -> short landing -> hop -> A-held landing' chain); units 5/6 = capped ramp on unit 122, R+B push 5.75*(relu(pre122-18.5) - relu(pre122-20.5)) (first-Goomba release at the fatal A-held landings x 271-275).
- Call-5 deaths (game: max x): first Goomba 7 29 (random-driven); gap 2-3 0 2 8 14 19 20 22 25 (679-722; mostly 'F2' = A pressed while falling into the gap, landing with A held, plus random actions and the bouncing Goomba); gap 3-4 / pipe 4 15 21 23 (831-899); pit 1 9 13; pit 2 16 24 27 (1409-1435); post-pit-2 Goomba pair 1 5 11 12 17 18 (1512-1526; e.g. games 1 and 5 steered Left / hopped with L+A at x 1463-1495, game 18 was blocked at x 1490 by the mid-height brick at 1504-1519, game 12 ran with R+B and never jumped) while games 3 4 6 10 26 28 passed the pair; Koopa ~1647-1659 (4 10); x 1756-1782 (6 26 28; the ?-block / x-1800 Goomba pair area); 1965 (3).
- Dominant root cause: 'F2' (A pressed while falling, landing with A held, so the wanted jump cannot start). Round 4 established that NO landing or falling signal exists in the trained units, their cells, or the conv features (work/analysis/landing/REPORT.md); only zone-specific handles (e.g. an enemy-distance unit with a capped ramp, or upstream causes like braking) have worked.

DATA AND TOOLS:
- log/calls/NNN/{result.json, trace.npz} for NNN = 000..005. trace.npz per decision: episode, step, x_before, q (12), action, random, hidden (512, float16), picture (newest 84x84 frame). Observation of row i = pictures of rows i-3..i of the same episode.
- State tables: work/analysis/state/state_000.npz .. state_005.npz (see work/analysis/state/README.md).
- work/scripts/util.py: load_call, valid_rows, obs_for, qh(weights, obs) exact, features, load_weights, base(), write_png/montage. Current network: load_weights('work/try4.npz'); build candidates on top of it.
- Reports (read what you need): work/analysis/{units,stuck,pipes,enemies,pipezone,pits,late,g1,lateleft,pairs,gap23,critic,landing,far,pit1,critic2}/REPORT.md (stuck/report.md). Level map beyond x 900: late/REPORT.md section 2 and far/REPORT.md section 2. Pair geometry and Goomba detector: pairs/REPORT.md, pairs/goomba.py. Replay tools on any candidate .npz (REF can usually be given): landing/la_replay.py FILE [REF] (calls 0-4: take-off delays, K1-K3 cuts, F2 releases, all step-1/2/3 pivots, apex brakes), gap23/g20_replay.py FILE [REF] (pipe-2 apex brakes must all be kept), pairs/r01_replay.py FILE [REF] --brief, late/l30_replay.py FILE [REF], pit1/p21_replay.py, critic2/k28_replay.py. Extend to call 5 with your own scripts where needed.
- Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up. A-holding: 2,4,5,7,9. Random actions replace 5% of decisions (part of the test). The final score uses UNSEEN games: edits must work by mechanism, not by fitting these 30 games.

DELIVERABLE: a detailed markdown report in your area (numbers, scripts, pictures checked), plus any candidate edits as full weight files (float32, all arrays, built on work/try4.npz; protected arrays bit-identical to base.npz) named cand_<name>.npz in your area, each replayed offline on the recorded observations of calls 0-5 against the step-4 network (decisions changed by zone, A flips, Left flips, earlier steps' pivots kept, pipe-2 apex brakes kept, first changed decision per game of call 5). Prefer small, mechanism-based edits; say honestly when something is bad luck or has no handle.`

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
  { key: 'critic3', units: '(none needed; if you build a corrected variant, use 14 or 16)', task: `YOUR AREA: work/analysis/critic3/
QUESTION: Adversarially review step 4 with call 5 (its own play) and calls 0-4. (a) Unit 12 (relu(pre227-16) -> Left -3): where did it fire and decide in call 5, did pit-1 deaths drop as designed (call 4: 4; call 5: 2 - which mechanism killed games 9 and 13?), what did its pipe-3-top braking removal do (gap 3-4 outcomes), any firing before pipe 3? (b) Units 5/6 (capped ramp on 122 -> R+B): did games 0, 8, 27 release and jump at x ~280 and pass the first Goomba (call 5: 0 -> 699, 8 -> 681, 27 -> 1409)? Any misfire elsewhere (other Goombas, the gap-2-3 Goomba, the pairs, the Koopa) or any take-off delayed? (c) Per-game first divergences call 4 -> call 5 and attribution; classify losses (games 9, 10, 18, 24 and others) as systematic harm or chance. (d) Robustness probes (HUD digits, camera shifts, ?-block flash phase) for both new edits, as in critic/REPORT.md. Recommend keeping, resizing or reverting with statistics; build a corrected candidate on work/try4.npz only if something is systematically harmful.` },
  { key: 'pair2', units: '3, 8, 9', task: `YOUR AREA: work/analysis/pair2/
QUESTION: The post-pit-2 Goomba pair (walking left at ~1510-1560) is again the biggest late cluster: call 5 had 6 deaths and 6 passes; call 4 had 1 death and 5 passes. Step 3's unit-122 -> A vote produces the jump only when Mario is on the ground with A released in the window x ~1490-1504 (dc1 31-48; pairs/REPORT.md). Classify all arrivals in calls 4-5 (and 0-3): how Mario arrived (landing x after pit 2, hops, Left steering with L / L+A at x 1460-1500 and their Q margins, the mid-height brick at 1504-1519 blocking him, random actions), what decided each outcome. Then look for a principled edit for the failing arrival patterns: e.g. (1) a Left veto in the pair approach if any trained unit or thresholded copy marks that approach (the lateleft and pairs reports found weak handles: 228, 421, 486 - re-check with calls 4-5 data), so that early L+A hops at dc1 50-80 become R+B and Mario reaches the window on the ground; (2) a stronger or earlier A vote. Replay any candidate on calls 0-5 against step 4 (pair arrivals, the gap-3-4 descents where unit 122 also fires, the first Goomba where units 5/6/10 act, apex brakes).` },
  { key: 'koopa', units: '11, 13', task: `YOUR AREA: work/analysis/koopa/
QUESTION: Beyond the pair: the Koopa (walks left from ~x 1705; deaths at 1647-1674 in calls 2, 4, 5) and the x-1800 Goomba pair / ?-block area (deaths 1756-1794), and game 3's death at 1965 in call 5. The far report (calls 0-4) found F2 in 5 of 8 far deaths and no far-specific handle. Re-examine with call 5 (more arrivals: games 3 4 6 10 26 28): classify every arrival and death, and test whether a zone-specific release in the style of step 4's units 5/6 is possible at the Koopa: an enemy-distance unit (e.g. 122, 129, 93, 26 or any unit that responds to the Koopa on the ground) whose value at the fatal A-held landings in front of the Koopa exceeds every recorded take-off/hold where a release would hurt, with a capped ramp so that the network's own press follows one decision later. Same question for the x-1800 pair. Build candidates only if the separation is clean; replay on calls 0-5 against step 4.` },
  { key: 'gap23b', units: '14, 16', task: `YOUR AREA: work/analysis/gap23b/
QUESTION: The gap between pipes 2 and 3 killed 8 games in call 5 (0 2 8 14 19 20 22 25). Round 3 (gap23/REPORT.md) found: the main route is an early long jump over pipe 2 (take-off x 510-537) with two L+A apex brakes, which survives the phase-locked bouncing Goomba 6/7; base-route arrivals are a lottery; F2 in the descent (the position-triggered A press at x ~645-673 while Mario is still in the air) is the common killer; no falling detector exists. Re-examine with calls 4-5 (games 0 and 8 now arrive after the first-Goomba fix): for each death, the route and the decisive decision. Then look for UPSTREAM levers that change the route rather than the descent, e.g. (a) whether a trained unit marks the slow/left approaches that lead to the base route or to slow pipe-2 crossings (game 0 jumped with L+A+B at x 579 and crossed pipe 2 at dx 7), so that the network takes the early long jump instead; (b) whether the descent press at x 645-673 can be suppressed only when Mario is HIGH (feet row <= 60, i.e. at least 2 decisions before the touchdown) using any unit or thresholded copy that tracks height in that scene (the release would then be complete before the touchdown, where the network presses again) - check carefully against the braked-route touchdown take-offs and the pipe-3 run-up holds (C1). Build candidates only if clean; replay on calls 0-5 against step 4 with the apex-brake check (gap23/g20_replay.py) and C1 pivots.` },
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
