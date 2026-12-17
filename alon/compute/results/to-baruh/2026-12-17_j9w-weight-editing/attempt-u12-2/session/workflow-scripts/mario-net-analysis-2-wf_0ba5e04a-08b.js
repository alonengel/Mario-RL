export const meta = {
  name: 'mario-net-analysis-2',
  description: 'Round 2: independent designs for the pipe-3 A-release problem, plus pits and late enemies, on traces 000-002',
  phases: [
    { title: 'Analyze', detail: 'four analysts on the current network (step 2)' },
  ],
}

const COMMON = `You are an analyst on a team hand-editing a small neural network (a DQN that plays Super Mario Bros 1-1).
FIRST read, completely: <packet>\\README.md, <packet>\\work\\BRIEF.md (HARD RULES + data + tools) and
<packet>\\work\\BRIEF2.md (progress so far + current network + new traces). Follow the HARD RULES strictly: never run
mario_tool.py scoring commands (baseline/score/step/tokens); only write inside your own folder work/agents2/<your-name>/ (create it);
never read files outside <packet>; no training, no fitting/regression, no automated search or parameter sweeps over weights.
Choose every number of an edit by explicit reasoning from measured margins/activations; you may verify ONE or TWO hand-designed
variants offline on recorded states (that is a check, not a search). Use bash with <python>; write scripts with
the file-writing tool. Render pictures with work/scripts/render.py (use an --out name prefixed with your name) and look at them with Read.
The CURRENT network is log/steps/02/network.npz: all proposals are edits ON TOP of it (any of 7.weight, 7.bias, 9.weight, 9.bias;
445+ hidden units are dead and can be reused, but units 177 (step 1) and 122 (used by step 2) are taken; pick dead units and state
which). Use traces 000, 001 and 002 (and their feature caches) as evidence; the network that produced trace 000 is base.npz, 001 is
log/steps/01/network.npz, 002 is log/steps/02/network.npz. Because the final score is measured on UNSEEN games (other random starts
and 5% random actions), prefer edits that encode a general behaviour for a visual situation, check that they are robust (activation
margins, behaviour across all recorded approaches of that situation, not just the failures), and report side effects honestly
(every recorded greedy decision that changes, by situation). Your final answer must be the structured output.`

const FOCUS = [
  {
    key: 'pipe3-scroll-clock',
    prompt: `Your name: pipe3-scroll-clock. Problem: 13 of 30 games now die in the pipe-3 region because Mario reaches the face of pipe 3
(x~722) with A still held (see BRIEF2), so the step-1 unit's R+A+B cannot start a jump until a random release, and the gap goomba kills him.
Design a mechanism that guarantees at least one decision WITHOUT A after Mario has landed in the pipe2-pipe3 gap and before (or at) the
pipe-3 face, followed by an A press while standing (either a running jump from the gap, or a standing jump at the face). Angle to explore
first: use the camera as a clock. While Mario runs toward the pipe, the screen scrolls; once he stands at the face it stops, and the 4-frame
stack becomes static about 3 decisions later. A "tall pipe close ahead AND camera scrolling" detector -> R+B (release), combined with the
existing step-1 unit (or a sharper static-only stuck detector) -> R+A+B at the static face, would produce release-then-press without randomness.
The conv-semantics analyst of round 1 (work/analysis1/conv-semantics.md) built candidate detectors: STUCK S3 = f2538+f2530+f1214 (static,
4-tile pipe at picture cols 28-43) and RELEASE2 f2392 (4-tile pipe 9-90 px ahead) with -0.25*S3 inhibition; and unit 177 (step 1) fires
during some approach states too (check how often, it may fight the release). Measure, on every recorded approach to pipe 3 and pipe 4 in
traces 000-002 (successful and failed), the sequence of detector activations decision by decision (Mario height trackers from round 1 can tell
air vs ground), and design the edit so that (a) successful run-up jumps over pipe 3/4 are not broken, (b) a landing with A held is followed by
a release before the face, (c) at the static face R+A+B follows. Also consider pipe 2 (3 tiles) and pipe 4 (same 4-tile shape).`,
  },
  {
    key: 'pipe3-units',
    prompt: `Your name: pipe3-units. Problem: 13 of 30 games now die in the pipe-3 region because Mario reaches the face of pipe 3 (x~722)
with A still held (see BRIEF2): he releases A while descending from the pipe-2 jump but presses A again before landing (wasted press),
lands in the gap holding A, and the step-1 unit (177) then keeps R+A+B at the face, so no jump until a random release; the gap goomba kills him.
Work INDEPENDENTLY of the camera-clock idea (another analyst does that): look for a solution in terms of the existing hidden units and
the network's own action logic. For example: (1) prevent the wasted A press during the descent into the gap (find what drives R+A+B/R+A
over noop/R+B in descending decisions there, e.g. units 447/429/153/322/379, and whether a gated change can keep the release until
landing); (2) make the first decision after landing in the gap a release; (3) make the network itself jump over pipe 3 with a good
running jump from the gap (what distinguishes the successful crossings in traces 000-002?). Quantify every recorded approach to pipe 3
(passes and failures) in traces 000-002: when A is pressed/released relative to landing (use the Mario height trackers from round 1:
work/agents/pipe3/marioy.npz for call 000 and the estimator work/agents/pipe3/mario_y.py, or action-prior's mario_pos.py), and show what
your edit changes. Be concrete: exact indices and values, offline check on all three traces, side effects listed.`,
  },
  {
    key: 'pits',
    prompt: `Your name: pits. Problem: pit 1 (about x 1104-1136) and pit 2 (about x 1376-1424) now kill several games: in call 001 games
10, 20, 22 die at x 1420-1432 (pit 2), game 18 at 1118 and game 3 at 1129 (pit 1?); in call 002 games 3, 8, 18 (1113-1129) and
7, 10, 11, 22, 26 (1417-1434). Also some die at x~1232-1244 (goomba falling onto the ?-block row, round-1 late-failures analysis).
Determine for every recorded pit approach in traces 000-002 (successful crossings and deaths) the decision sequence: run-up speed, where A
was released and pressed (on the ground or in the air), jump start x relative to the pit edge, and the cause of failure (no jump, late jump,
A held from an earlier landing, left steering in the air, noop/up cutting the rise, random action). Look at pictures. Find hidden units or
conv features that signal "pit close ahead" now that there are more recorded pit approaches (round 1 found none with 50 states; you have
more now), and units that drive the bad decisions. Propose edits that make the network jump at pits reliably (correct timing, A released
before, held while rising, no left steering), with offline checks and side effects. If no safe edit exists, say so and explain why.`,
  },
  {
    key: 'late-enemies',
    prompt: `Your name: late-enemies. Problem: deaths by enemies and the pipe-4 area after pipe 3. In call 002, 5 games end at x 804-898
(4, 5, 6, 15, 28): goomba pair between pipe 3 and pipe 4, and pipe 4. In call 001/002 games 2, 20 (x~1519) and call 001 game 26 (1523)
die against the goomba pair on the slope just after pit 2 (x~1500-1520); game 28 of call 001 died at 1670. For every recorded encounter with
these enemies in traces 000-002 (survivals and deaths), determine what the network does (jump timing relative to the enemy distance, A
held/released, left steering in the air (L+A), noop/R+B running into them), and what distinguishes survivals from deaths. Find the hidden
units that encode "enemy close ahead" in these places (unit 122 is one; check 139, 432 and others) and the decisions that are wrong.
Also check the step-2 edit's side effects at x 763-804 (it changed some mid-air decisions there to L+A or R+B: do they help or hurt?).
Propose edits (with offline checks and side effects) that make the network jump over or stomp these goombas more reliably.`,
  },
]

const SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string', description: 'Key findings, concise but complete, with measured numbers' },
    mechanism: { type: 'string', description: 'What the network does wrong (or right) and why, in terms of units/weights/game mechanics' },
    proposed_edits: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          exact_change: { type: 'string', description: 'Precise arrays, indices and values of the change, relative to log/steps/02/network.npz' },
          rationale: { type: 'string', description: 'Why this change, and how each number was chosen by reasoning' },
          offline_check: { type: 'string', description: 'Measured effect on recorded states of traces 000-002: greedy changes, where, to what' },
          expected_effect: { type: 'string' },
          risks: { type: 'string' },
          file: { type: 'string', description: 'Path of the built .npz (full network = current network + this edit)' },
          confidence: { type: 'string', enum: ['low', 'medium', 'high'] },
        },
        required: ['name', 'exact_change', 'rationale', 'offline_check', 'expected_effect', 'risks', 'file', 'confidence'],
      },
    },
    open_questions: { type: 'string' },
    files: { type: 'array', items: { type: 'string' } },
  },
  required: ['summary', 'mechanism', 'proposed_edits', 'open_questions', 'files'],
}

phase('Analyze')
const results = await parallel(FOCUS.map(f => () =>
  agent(`${COMMON}\n\n${f.prompt}`, { label: `analyst2:${f.key}`, phase: 'Analyze', schema: SCHEMA })
    .then(r => ({ key: f.key, ...r }), e => ({ key: f.key, error: String(e) }))))
return results.filter(Boolean)
