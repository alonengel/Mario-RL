export const meta = {
  name: 'mario-net-analysis',
  description: 'Parallel analysts study the baseline trace of the Mario DQN and propose reasoned weight edits',
  phases: [
    { title: 'Analyze', detail: 'one analyst per failure mode / mechanism, reading the baseline trace' },
  ],
}

const COMMON = `You are an analyst on a team hand-editing a small neural network (a DQN that plays Super Mario Bros 1-1).
FIRST read <packet>\\README.md and <packet>\\work\\BRIEF.md completely; the BRIEF lists HARD RULES that you must follow
(never run mario_tool.py scoring commands; only write inside your own folder work/agents/<your-name>/; never read files outside
<packet>; no training/fitting/automated search over weights). Use the bash tool with
<python> to run Python scripts you write into your own folder (write scripts with the file-writing tool, not heredocs).
Images: render.py writes PNGs to work/img/ (use an --out name prefixed with your name) and you can look at them with the Read tool.
Your job is to UNDERSTAND a specific aspect deeply, using statistics on the recorded trace (log/calls/000/trace.npz), the cached conv
features (work/cache/feat000.npz), pictures, and the weights (base.npz), and then to PROPOSE concrete, mechanistically justified
edits of 7.weight / 7.bias / 9.weight / 9.bias. Every number in an edit must be justified by reasoning (margins you measured, activation
scales), not by trying many values. You may verify a proposed edit offline on the recorded states (recompute Q with the edited
weights for the recorded states: hidden = relu(feat @ W7.T + b7), Q = hidden @ W9.T + b9) and report how many greedy actions change
and where (by x range and by situation). Report results precisely; say clearly what is measured vs guessed.
Remember: the final score is measured on DIFFERENT random games (other random starts and random actions), so prefer edits that encode
a general behaviour for a visual situation, not edits tied to specific recorded games. Also prefer small, targeted edits.
Your final answer must be the structured output.`

const FOCUS = [
  {
    key: 'stuck-units',
    prompt: `Your name: stuck-units. Focus: the "stuck" states (max Q < 5) and the units active in them (322, 349, 367, 379, 432, 137, 463,
also check 244, 335, 148 and any others you find). Questions: (1) Where exactly are these units active (x ranges, games, Q ranges,
also in intermediate states 5 < maxQ < 40 and in normal states maxQ > 40)? What visual situation does each encode (look at pictures where
each is most/least active; inspect which conv channels/positions their 7.weight rows read most strongly)? (2) Which units drive the
bad choices (A, L+A+B, up, ...) over rightward actions in stuck states (decompose Q[a]-Q[b] into per-unit contributions)? (3) Propose a
W9 (and/or 9.bias) edit that makes the greedy action rightward (R+A+B, or R+A, argue which) in stuck states, while changing as few
normal-state decisions as possible. Quantify offline: fraction of stuck states whose greedy action becomes rightward, number of normal and
intermediate states whose greedy action changes (and to what, at which x). Think about the jump rule (A must be released for one decision
before a new jump): with a constant greedy action in a static stuck state, how does Mario get over a pipe (random actions are 5%)?
Is R+A+B or R+A or R+B best as the stuck action, given that being stuck already scores the same as dying?`,
  },
  {
    key: 'goomba1',
    prompt: `Your name: goomba1. Focus: the first enemy encounter, x ~ 150-330. 7 of 30 games die at x 305-313; 23 survive. Compare
survivors and victims in that x range: actions, jump start x (A pressed after a decision without A, while on the ground), Q values,
random actions, the pictures (where is the goomba relative to Mario; does Mario bump the ?-block at x~256 and fall early?).
Identify the decisive decision(s) that separate survival from death and the hidden units that drive those decisions (per-unit
contributions to the relevant Q differences). Propose an edit (if one is feasible and safe) that makes the network handle goomba 1
reliably (e.g. jump at a better distance / avoid the ?-block / stomp), with an offline check of which recorded decisions change.
Also state honestly if no safe edit exists for this failure and why.`,
  },
  {
    key: 'pipe3',
    prompt: `Your name: pipe3. Focus: pipes 2 and 3, x ~ 540-760. 14 of 30 games pass pipe 3, 12 fail there (x 681-723). Reconstruct, for
every game that reaches x>=540, the sequence: jump over pipe 2 (where it starts, how long A is held), landing in the gap between pipe 2 and
pipe 3 (x~640-722), whether A is released after landing, where the next jump starts, and whether pipe 3 is cleared. Use pictures to
confirm when Mario is in the air vs on the ground (Mario's y position can be estimated from the picture; the 4-frame stack is in
feat000 idx). Find what distinguishes passes from failures. Find the hidden units that make the network release A / re-jump (or fail to)
and the goomba in the gap. Propose an edit that improves pipe-3 crossing (for example: when standing or just landed in the gap with pipe 3
ahead, prefer a decision without A followed by R+A+B; or make the pipe-2 jump land earlier), with offline check of which recorded
decisions change and how. Be concrete about the mechanism; avoid edits that only fit these 30 games.`,
  },
  {
    key: 'conv-semantics',
    prompt: `Your name: conv-semantics. Focus: what the 3136 conv features (64 channels x 7 rows x 7 cols) and the ~65 active hidden units
encode, and whether dead hidden units can be repurposed as hand-built detectors. Steps: (1) Estimate, per channel, which visual objects
drive it (Mario, pipes, goombas, ground, pit/gap, blocks, HUD text, sky) and where; e.g. compare channel activation maps on chosen frames
and how they move when Mario/objects move; Mario is usually near screen x~112/256 (picture col ~37/84) when running, at the left edge when
pinned. (2) For the most important active hidden units (largest |W9| differences between the main actions, or most often active), read
their 7.weight rows: which channels/positions dominate; give a short interpretation. (3) Design recipes (by reasoning, not fitting) for
detectors built from a dead unit: a) "Mario pinned at left screen edge", b) "pipe/wall directly right of Mario", c) "Mario static (the 4
frames are nearly identical)" if the conv features allow it (layer 0 sees all 4 frames), d) "pit ahead" if feasible. For each, give the
exact 7.weight row recipe (a few chosen feature indices with simple weights) and 7.bias, and report its activation on recorded states:
where it fires (x ranges, game situations) and false positives. List which units are dead (never active) so they can be reused.`,
  },
  {
    key: 'late-failures',
    prompt: `Your name: late-failures. Focus: everything after pipe 3: the 6 games ending at x 800-899 (between pipe 3 and pipe 4, incl.
ep 5 stuck at x=818 pressing A, ep 24 pinned at x=812, ep 20/21 at pipe 4) and the 5 games that got beyond x 1000 (ep 26 x=1122, ep 12
x=1231, ep 9 x=1244, ep 17 x=1410, ep 2 x=1792). For each, determine the cause of death/stall (pit, goomba, koopa, pipe, timer) with
pictures and the action/Q sequence, and the decisive decision. Identify recurring mechanisms (e.g. jumping too late at pits, holding A so
no new jump, choosing A without right at pipe 4, the goomba pair between pipe 3 and pipe 4). Find the hidden units involved. Propose
edits that fix recurring mechanisms (with offline checks), and say which failures are just random-action bad luck.`,
  },
  {
    key: 'action-prior',
    prompt: `Your name: action-prior. Focus: the global action preferences encoded in 9.bias and in the shared parts of W9. Questions:
(1) For each recorded greedy decision, compute the margin M = max Q over non-rightward actions {0,5,6,7,8,9,10,11} minus max Q over rightward
actions {1,2,3,4}. Report the distribution of M by state category (normal maxQ>40, intermediate 5-40, stuck <5) and by x range, and what
the network does with non-rightward actions in normal play (where do noop / A / left / up / down get chosen with Q>40, and do they look
purposeful, e.g. waiting for a goomba, mid-air steering, or harmful). Use pictures for a sample. (2) Same for R+A+B vs R+B and R+A vs R+A+B:
when does the network choose to hold A vs not? Is there evidence that it releases A on the ground before jumps? (3) Reason about a 9.bias
change that lowers non-rightward actions by a constant P: from the margin distribution, explain what fraction of decisions in each category
would change for a P you choose by reasoning (e.g. P chosen to exceed the typical stuck-state margin but below typical normal margins),
and what the risks are. Also consider penalizing only some of them (left variants, up, down, A-alone, noop). Give a recommendation.`,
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
          exact_change: { type: 'string', description: 'Precise arrays, indices and values (or formula) of the change, relative to base.npz' },
          rationale: { type: 'string', description: 'Why this change, and how each number was chosen by reasoning' },
          offline_check: { type: 'string', description: 'Measured effect on recorded states: how many greedy actions change, where, to what' },
          expected_effect: { type: 'string' },
          risks: { type: 'string' },
          confidence: { type: 'string', enum: ['low', 'medium', 'high'] },
        },
        required: ['name', 'exact_change', 'rationale', 'offline_check', 'expected_effect', 'risks', 'confidence'],
      },
    },
    open_questions: { type: 'string' },
    files: { type: 'array', items: { type: 'string' }, description: 'Scripts/images you created (paths)' },
  },
  required: ['summary', 'mechanism', 'proposed_edits', 'open_questions', 'files'],
}

phase('Analyze')
const results = await parallel(FOCUS.map(f => () =>
  agent(`${COMMON}\n\n${f.prompt}`, { label: `analyst:${f.key}`, phase: 'Analyze', schema: SCHEMA })
    .then(r => ({ key: f.key, ...r }), e => ({ key: f.key, error: String(e) }))))
return results.filter(Boolean)
