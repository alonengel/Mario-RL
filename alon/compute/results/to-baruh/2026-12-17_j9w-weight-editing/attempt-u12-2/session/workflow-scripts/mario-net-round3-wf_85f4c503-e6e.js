export const meta = {
  name: 'mario-net-round3',
  description: 'Round 3: design release-then-jump zones (pipes, pits) and a goomba-group place detector; adversarially review each design',
  phases: [
    { title: 'Design', detail: 'three designers on top of step 3' },
    { title: 'Review', detail: 'one adversarial reviewer per design' },
  ],
}

const COMMON = `You are on a team hand-editing a small neural network (a DQN that plays Super Mario Bros 1-1).
FIRST read, completely: <packet>\\README.md, <packet>\\work\\BRIEF.md (HARD RULES + data + tools),
<packet>\\work\\BRIEF2.md and <packet>\\work\\BRIEF3.md (history, current network, where games end now).
HARD RULES: never run mario_tool.py scoring commands (baseline/score/step/tokens); only write inside your own folder
work/agents3/<your-name>/ (create it); never read files outside <packet>; no training, no fitting/regression, no automated
search or parameter sweeps over weights: choose every number by explicit reasoning from measured margins/activations, and verify at most
ONE or TWO hand-designed variants offline on recorded states. Use bash with <python>; write scripts with the
file-writing tool (no heredocs, no shell loops with variables: the permission checker blocks them; run one python script per command).
Render pictures with work/scripts/render.py (--out name prefixed with your name) and view them with Read.
The CURRENT network is log/steps/03/network.npz; all edits go ON TOP of it. Used units: 177, 401, 246 (do not reuse); pick dead units
(check they are never active in calls 000-003) and state which. Evidence: traces 000-003 with feature caches work/cache/feat00C.npz
(trace 000 was produced by base.npz, 001 by log/steps/01, 002 by log/steps/02, 003 by log/steps/03). The final score is measured on
UNSEEN games (other random starts, 5% random actions), so edits must encode general behaviour for a visual situation of level 1-1,
robust to the camera offset and Mario's speed; report every recorded greedy decision your edit changes (by place and situation).`

const DESIGNS = [
  {
    key: 'pipe-release',
    prompt: `Your name: pipe-release. GOAL: get Mario over pipe 3 (and pipe 4) without waiting for a random release. Strategy to implement
and evaluate: "approach a tall pipe with A released, then jump near the face". Concretely, a release zone (tall 4-tile pipe close
ahead while the screen scrolls, Mario not yet at the face) that pushes R+B, so that whatever Mario pressed in the air is released; then the
existing unit 177 (or the network's own trigger) presses R+A+B close to the face, giving a running jump that rises along the face and
clears the 64 px pipe (a jump that starts ~10-30 px before the face with speed rises ~30-40 px before touching the face, then keeps rising
to ~70-80 px). Start from the RELEASE2 detector of round 1 (work/analysis1/conv-semantics.md: f2392 '4-tile pipe 9-90 px ahead' minus
0.25*S3, threshold 2, R+B +2) and the round-2 evaluation of it (work/analysis2/pipe3-scroll-clock.md, which rejected it mainly because it
removes the take-off of run-up passes at x~670; argue whether that matters if the take-off then happens at x~697-712 instead, using the
physics and the recorded face jumps). Design the best version on the CURRENT network: which zone (distance range) should release, how
strong, how to make sure the release ends early enough for the press to happen on the ground before or at the face, how it interacts with
unit 177 (which fires 69-79% of decisions 2 before arrival), and what happens at pipe 4 and pipe 2. For EVERY recorded approach to pipe 3
and pipe 4 in traces 000-003 (use the Mario height trackers from rounds 1-2, e.g. work/agents2/pipe3-units/track00C.npz via its
tracker.py for call 003), simulate decision by decision what your edited network would choose until the first deviation and reason
about what happens next (where the release, the press, the take-off happen and whether the jump clears). Give a per-approach table and an
honest estimate of passes/failures vs the current network. Build the final npz (current network + your edit) in your folder.`,
  },
  {
    key: 'pit-release',
    prompt: `Your name: pit-release. GOAL: stop pit deaths caused by arriving at the take-off point with A held. In call 003, games 7, 10, 11
die in pit 2: they hop with 'A' (A alone) at x~1323-1347, land with A still held, and the step-3 pit unit 401 (which pushes R+A+B at the
edge and R+A in the air) cannot start a jump. Pit 1 has the same failure (round-2 analysis: c0e26, c1e3 pressed in the air and held
R+A+B through the run-up). Read work/analysis2/pits.md first (unit 37, intact-ground features, Mario trackers, Q patterns). Design a
"release zone" before each pit's take-off zone (e.g. 40-90 px before the edge for pit 2 and the corresponding range at pit 1, where the
network's standard long jump at pit 1 takes off ~66-96 px before the edge - do not break that), that makes the network release A
(R+B) for at least one decision while on the ground, so that the existing pit unit's R+A+B at the edge (or the network's own trigger)
starts a real jump; or alternatively suppress the pointless 'A' hops at x~1320-1350 if that is cleaner. Find the zone signal from
conv features or units with explicit position reasoning (the pit-edge position in the picture, camera offsets ±9 px), check every
recorded approach to pit 1 and pit 2 in traces 000-003 decision by decision (what changes, what would happen next), and build the
final npz (current network + your edit) in your folder.`,
  },
  {
    key: 'goomba-group',
    prompt: `Your name: goomba-group. GOAL: get Mario past the group of 3-4 goombas on flat ground at about x 1950-2020 (call 003 games 2, 8,
20, 22, 26 die there: running into them with R+B, or steering left in the air with L+A and landing on one). Step 3 solved a similar
place (the goomba pair at x~1500) with unit 246 = relu(f114+f2517+f2752+f2778-12.5) -> R+A+B +6, a place detector made of conv features
that see the fixed scenery (blocks/bricks) at that x (see work/analysis2/late-enemies.md for how those features were chosen). Note unit 246
already fires at x~1782 (value 15.8, the earlier pair). Study all recorded approaches to x 1850-2030 in traces 000-003 (only a few games;
use pictures: where the goombas are when Mario arrives, what the network does, when a jump would have to start to clear or stomp them,
noting the group spans ~60-80 px and walks left ~2.75 px/decision), and design a place detector + action push (likely R+A+B, which also
cancels left steering in the air and holds A while rising) for this spot, with the threshold and gain chosen from measured margins and
checked to be silent elsewhere in traces 000-003. Also look at what kills game 18 at x 1662 (call 003) and say whether the same approach
applies. Build the final npz (current network + your edit) in your folder.`,
  },
]

const DESIGN_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    mechanism: { type: 'string' },
    exact_change: { type: 'string', description: 'Precise arrays, indices and values relative to log/steps/03/network.npz' },
    rationale: { type: 'string', description: 'How every number was chosen by reasoning' },
    offline_check: { type: 'string', description: 'All recorded greedy decisions that change in traces 000-003, by place/situation' },
    per_approach_prediction: { type: 'string', description: 'Approach-by-approach reasoning of what happens next, with an estimate of net passes' },
    expected_effect: { type: 'string' },
    risks: { type: 'string' },
    npz: { type: 'string', description: 'Path of the built full network (current network + edit)' },
    builder: { type: 'string', description: 'Path of the python script that builds it from log/steps/03/network.npz' },
    recommend: { type: 'string', enum: ['yes', 'trial-first', 'no'] },
  },
  required: ['summary', 'mechanism', 'exact_change', 'rationale', 'offline_check', 'per_approach_prediction', 'expected_effect', 'risks', 'npz', 'builder', 'recommend'],
}

const REVIEW_SCHEMA = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['sound', 'sound-with-fixes', 'unsound'] },
    verified_claims: { type: 'string', description: 'Which claims you re-measured yourself and what you found' },
    problems: { type: 'string', description: 'Concrete problems found (wrong numbers, missed side effects, broken situations, rule violations)' },
    suggested_fixes: { type: 'string' },
    expected_net_effect: { type: 'string', description: 'Your own estimate of the effect on the 30-game mean and on unseen games' },
  },
  required: ['verdict', 'verified_claims', 'problems', 'suggested_fixes', 'expected_net_effect'],
}

phase('Design')
const results = await pipeline(
  DESIGNS,
  d => agent(`${COMMON}\n\n${d.prompt}`, { label: `design:${d.key}`, phase: 'Design', schema: DESIGN_SCHEMA }),
  (design, d) => agent(`${COMMON}\n\nYour name: review-${d.key}. You are an ADVERSARIAL REVIEWER. Another analyst designed the edit below.
Try hard to find what is wrong with it: re-measure its key claims yourself with your own scripts (load its npz and the current network,
recompute Q on traces 000-003 from the feature caches, list changed greedy decisions), look for side effects it missed (other places in
the level where its detector fires, situations where it removes a needed A press or forces a bad action, interaction with units 177,
401, 246 and the step-2 change), check that the numbers were chosen by reasoning and not by search, and check the physics arguments
against the recorded data. Do not modify its files; write your scripts in your own folder work/agents3/review-${d.key}/.
DESIGN (JSON): ${JSON.stringify(design)}`, { label: `review:${d.key}`, phase: 'Review', schema: REVIEW_SCHEMA })
    .then(r => ({ key: d.key, design, review: r }), e => ({ key: d.key, design, review: { error: String(e) } })),
)
return results.filter(Boolean)
