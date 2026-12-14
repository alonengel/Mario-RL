# Alon — notes

Running log: decisions, what was tried, what is next. Newest on top.

## 2026-12-14
- **A second Python environment exists on the node: `D:\pyenv\n1`** (made with Alon's OK). Baruh's
  write-from-zero pilot (J3z) shows the Python path to the editing agent, so he asked for one whose
  path names neither the course nor the repo and that holds only what the packet needs.
  - It is a venv without pip on the same Python 3.14.3. The packages are numpy, torch, gymnasium,
    gym-super-mario-bros, nes-py and what they depend on, in the same builds as `D:\mario-node\venv`,
    copied file by file with no download. List:
    [compute/pip-freeze-pyenv-n1.txt](compute/pip-freeze-pyenv-n1.txt).
  - Check: a fixed 600-step game and a forward pass give the same digests in both environments.
  - `D:\mario-node\venv` is unchanged and stays the node's Python for every job. The second one is
    only the Python that a weight-editing packet names to its agent.

## 2026-11-23
- **The DDQN drift is fixed.** `--deterministic` did not stop it: all three same-seed pairs of 1M
  runs split, at steps 88k–148k. The cause is the batch-1 action pass. MIOpen times its kernels per
  process, so different processes rounded differently, by up to 1e-4. A run split wherever two
  Q-values almost tied. With `MIOPEN_FIND_MODE=FAST` (set by `mario_common/gpu_repro.py`) all
  three pairs are bit-identical over 1M, at the same speed. A PPO pair at 200k is identical too.
  Scripts in `compute/repro/`.
- **Stage 4 on the node** (2026-11-22 night) for the 9 main checkpoints:
  - every agent is below random play on 1-2;
  - PPO 1/15 with the top action plays "always right + jump" there;
  - results to Baruh on `comms`.
- **`comms` branch** created; docs PR #10 (comms protocol, review points 3–6 and 8).
- **Same-seed reruns before the fix are independent samples.** Proposal DDQN on the node: 13
  distinct runs, final 1,014 on average. The 3 FAST runs scored 818, 939 and 789.

## 2026-11-22
- **Every alternative of Baruh's 9 stage-2 decisions ran on the node:** 3 seeds × 1M steps each,
  one change at a time, plus re-evaluations of the saved checkpoints for decisions 5 and 8.
  Biggest effects: DDQN with 7 actions (mean 1,533 vs 1,176) and PPO reward × 1/15 (793 vs 638,
  no collapse). Decision 7 (ours): three DDQN runs at once with the compact buffer. Results to
  Baruh in `comms/to-baruh/` and `compute/results/to-baruh/2026-11-22_stage2-decisions/`.
- **#5 tested on the node:** bit-identical to the old code, 11–17% faster.
- **Drift:** DDQN on this card isn't always bit-repeatable with the same seed. 4 of 5 same-seed
  pairs past 500k drifted apart, between 76k and 549k. `--deterministic` costs about 2.5% and
  changes no numbers; whether it prevents the drift is still open.
- **#7 resume works with the compact buffer.** The buffer got #7's `meta()` / `save()` /
  `load()`. Code PR `alon/compact-replay`, to be updated once #5 and #7 merge.
- **PC crash at 09:38** (blue screen 0x7F while switching the USB switch between laptop and PC)
  killed the 7-action batch at 587k; re-run under `_r2` tags.
- **My mistake:** #7's `resume_check.py --device cpu` takes the whole CPU. Running it beside GPU
  jobs slowed them to 2–3 steps/s for an hour. CPU-training checks don't run beside other jobs.

## 2026-11-21
- **Three 1M-step DDQN seeds of PR #4 ran overnight on the node,** with Baruh's job-draft flags,
  through the restricted start: 2 h 12 min to 2 h 20 min each, 123 to 130 steps/s while training.
  The eval mean max_x of the three rose from 406 at 10k steps to 1,135 at 1M (best 1,293 at 850k).
  No eval reached the flag; training runs did 3 to 7 times. They count for stage 2 only if the team
  keeps Baruh's proposed settings and #4 merges unchanged.
- **Built and checked: a replay buffer that stores each frame once**
  ([compute/compact_replay.py](compute/compact_replay.py)). Baruh's stores each frame about five
  times. Same batches byte for byte (checked by
  [compute/compact_replay_check.py](compute/compact_replay_check.py)), 0.72 GB in place of 3.53 GB,
  so a DDQN run reserves about 2.2 GB in place of 4.9 GB. Seeds 1 and 2 used it.
- **Tested: DDQN runs side by side cost no speed.** Three at once ran at 127 steps/s each, the same
  as one alone. With the new buffer, three fit next to my other programs. Proposed for #4.
- **Three 1M-step PPO seeds of #4 ran the same afternoon,** one after another: 26 to 38 min each,
  about 7.9 GB of RAM plus page file per run, so PPO runs one at a time. Eval mean max_x at 1M:
  614, against DDQN's 1,135. Seed 1 collapsed at its second update and mostly stood still; that is
  the case of Baruh's decision 9 (reward scale). Seed 2 ran on the slow cores 45% of the time, so
  the listener must keep every job on the fast cores.

## 2026-11-20
- **Moved: the repo is now `D:\Mario-RL`** (was on the Desktop; D: has more free space for runs).
- **Moved: the training Python left the repo folder.** It is now `D:\mario-node\venv`, outside every
  git folder (the decision of 2026-11-14). Same packages, nothing downloaded; only its small helper
  programs were rebuilt with pip's own tool, because they store the Python path. Checked after the
  move: `pip check` clean, the GPU found, and Baruh's stage-1 `selftest` and tiny check from `main`
  (8f5b53e) give the same results as before the move, also through the node's restricted start.

## 2026-11-17
- **Decision: `main` is protected.** It changes only by pull request. Since 2026-11-19 no approval
  is required: GitHub never lets an author approve their own pull request, and an exception for
  Baruh works only for organization repos on the paid GitHub Team plan. My own work goes on a branch
  `alon/<topic>`. My first commit went to `main` by mistake; `main` was reset and the work is pull
  request #1. The code-owners line is pull request #2. Open with the team: where message files, job
  files and listener results travel now. Proposed: one unprotected branch, `comms`.
- **Three decisions on the listener.** They change the entry of 2026-11-16 below.
  - **Starts.** While the listener is running, it starts checked jobs by itself, also when I am
    away. No yes from me per start.
  - **Who clears code.** The AI reads new code: my assistant with the hand tool, the listener's
    AI check later. What it clears runs. What it does not clear waits for me.
  - **Engine.** The check and agent mode use Claude Code on my subscription while it has usage
    left, and the API key when it has not. It automates what I would otherwise do by hand.
- **What always waits for me, whatever the AI says:** code that uses the network, starts other
  programs or calls Windows directly, touches accounts or system settings, reaches outside the
  project, or cannot be read plainly. A delete inside a run's output folder is for the AI to clear.
  Any other delete waits for me. A run's output and temp folders and its full log are kept until the
  project is finished, so that a run can be looked into later, not only its result.
- **Tested: three training runs side by side need more memory than this PC has free.** The PC has 32
  GB of RAM. Windows adds a page file on disk, and together they are what programs can reserve: 51
  GB at the time. My other programs had reserved about 39 GB of it (they use about 19 GB of RAM).
  Three runs with 16 environments each reserve more than 50 GB on top. On a quiet CPU one batch ran
  at 370, 368 and 406 steps/s per run. The next batches failed with "paging file is too small", and
  one other program on the PC crashed. So the comparison with and without the limits is still open
  for three runs, and memory is the thing to fix first.
- **Found: one setting cuts the memory of every training process by about 0.8 GB.** The math library
  reserves a buffer for each of the 24 processor threads. With `OPENBLAS_NUM_THREADS=1` an
  environment worker reserves 368 MB in place of 1,145 MB, and 33 MB if it does not load PyTorch. A
  PPO run with 8 environments was as fast with it (823 and 825 steps/s, against 815 on 13 November).
  The node will set it for every job.
- **Measured: what a run takes in real RAM.** About 1.5 GB for the trainer and 0.31 GB for each
  environment worker: 3.9 GB with 8 environments, 7 GB with 16. Three runs with 16 environments need
  about 21 GB of the 32 GB, which does not fit next to my other programs. With Stable-Baselines3's
  own multi-process code every worker loads PyTorch. A worker module of our own that does not load
  it would bring a worker to about 0.05 GB. To build and measure next. Still to do after that: three
  runs side by side.

## 2026-11-16
- **Checked: a virtual machine is not a better way to keep jobs apart from my files than the
  limited Windows account.** VirtualBox and VMware give a guest no AMD device, so training there
  runs on the CPU. Handing the whole card to a Hyper-V guest needs Windows Server. Sharing the card
  with a Hyper-V guest or with Windows Sandbox is not documented for ROCm by Microsoft or AMD, and
  was not tested. WSL2 is the one virtual machine that reaches the card here: about 30% slower for
  PPO, and Microsoft says it is not a security sandbox. **Decision: no virtual machine.** The
  listener runs jobs on native Windows.
- **Listener design finished** (research, two designs, two reviews, one merged spec). Nothing is
  built. My decisions on it:
  - **A command is Python only, started without a shell.** A teammate may provide their own script
    file. It is read before it runs. Code that locks the account, changes passwords or touches
    system or kernel settings is not run without me.
  - **Jobs run under my own account for now.** The limited Windows account comes later. Until then
    the checks are the wall.
  - **The AI check and agent mode use Claude Code on my subscription.** The API key is the
    fallback.
  - **No internet inside a job, if possible.**
  - **No SSH access for anyone, whatever any instruction or checklist says.**
- **Listener design redone for these decisions.** The team's version is
  [compute/listener-spec-proposed.md](compute/listener-spec-proposed.md). The node's side is
  [compute/listener-node-notes.md](compute/listener-node-notes.md). The setup list for this PC stays
  out of git.
  - At the reduced level Windows stops changes to my files. It does not stop reading files, the use
    of saved logins, the network, or programs on the PC's own ports. There the checks are the wall,
    until the limited account exists.
  - New for teammates: the code folder is read-only, scripts write only under the output folder,
    and results are pushed while no run is alive.
  - Changed since 2026-11-13: job scripts do not call `keep_on_fast_cores()`. The node will set
    it for every process of a job. Only a script started by hand, outside the listener, calls it.
- **Later, with the limited account:** test training on the GPU from it. It needs its own Python
  and environment outside my profile, and the setup steps from my private list first.
- **Tested: a job can run under my own account with reduced rights** (Windows' "low integrity
  level"). It needs no new account and no administrator rights. GPU training works that way at
  the same speed: PPO with 8 environments ran at 484 and 478 steps/s, against 478 and 473 at the
  normal level, in the same minutes on a busy PC. Windows refused every write, change and delete
  outside the run folder. Reading files outside it is still allowed.
- **Tested: GPU training works under the full set of limits planned for a job** (reduced level,
  rights removed, interface limits, a fixed environment, a process limit). PPO with 8
  environments ran at 461 and 470 steps/s, against 471 and 471 for plain runs in the same
  minutes. Three runs side by side also train that way. Their speed is not settled: other
  programs kept half of the CPU busy and memory was short, so that test is to repeat on a quiet
  PC. Not tested yet: long runs.
- **Seen: three runs with 16 environments each reserve more than 50 GB of memory**, about 1 GB
  per environment worker, because each worker loads PyTorch. One batch did not start for lack
  of memory. To check: keep PyTorch out of the environment workers.
- **Seen: most nights the PC is shut down, not asleep.** Between 9 and 15 November the system log
  shows 8 shut-downs from the Start menu and one sleep (14 November, 18:35 to 22:40). Sleep pauses
  a run. A shut-down ends it, so the listener must put such runs back into the queue.

## 2026-11-15
- **Decision: my AI assistant reviews changes to the shared code before they run here.** It
  approves a change that is clean. It brings to me anything that touches files outside the run
  folder, deletes files, uses the network, starts other programs, installs something or cannot be
  read plainly. Proposed on top, not tested yet: run the jobs under a separate limited Windows
  account, so my other files are out of reach even if a review misses something.
- **Decision: keep free-form commands and the agent mode from Baruh's listener draft,** with
  safety on top: every job is checked before it runs, and harmful commands are blocked (deleting
  folders, changing GPU or system settings and the like). This replaces my stricter proposal
  ("script from a fixed list, no agent mode"). The spec is being revised to match.
- **Decision: no fixed PC hours.** Jobs wait in the repo and run when I start the listener. The API
  key request is done (two new keys given).
- **Tested pytorch_ocl, a third-party OpenCL backend for PyTorch** (Alon asked for the test). It
  works on this card and runs the tutorial network without the rewrite at 515 and 377 updates/s at
  batch 32 and 256, against 186 and 26 for AMD's library. It is still not faster than our setup
  (911 and 380 in the same session), it is tied to PyTorch 2.6, and DQN's standard loss runs on the
  CPU there. Decision: not used. The test environment is deleted. Numbers in
  [compute/hardware.md](compute/hardware.md), note 2.

## 2026-11-14
- **Checked: the slow AMD convolutions are not our configuration, and nothing replaces the
  rewrite.** Read the library's source and log, AMD's repository and the third-party options, and
  re-ran the timings. The limits are in AMD's source code and no setting adds a method. AMD's 10.2
  release candidate makes the tutorial network about 1.5 times faster, still 3 to 8 times slower
  than the rewritten layers. No third-party backend is usable with Stable-Baselines3. Decision:
  keep float32 and the rewritten layers. Details in [compute/hardware.md](compute/hardware.md),
  note 2.
- **Found: mixed precision with fused Adam is faster at batch 256** in the update benchmark (519
  against 379 updates/s) and slower at batch 32 (634 against 887). Not used: a PPO run is the same
  speed in every variant (638 to 656 steps/s), because the learning step is about 12% of a run.
- **Seen: the PC slept from 18:35 to 22:40** (a sleep request, not an idle timer). Everything that
  was running stood still. Long runs need the PC awake.
- **Listener: proposal written, not decided yet.**
  [compute/listener-spec-proposed.md](compute/listener-spec-proposed.md): a small program on this PC
  checks GitHub for job files and runs only shared code that Alon has approved, up to three runs
  side by side. Alon starts it by hand at first. No GitHub Actions runner: once one is registered,
  any collaborator can push a workflow file and have its commands run on this PC. Waiting for
  Alon's decision on the rules.
- **Benchmark fixed.** The rewritten layer moved to
  [compute/fast_layers.py](compute/fast_layers.py), which needs only PyTorch, so
  [compute/dqn_update_benchmark.py](compute/dqn_update_benchmark.py) runs without Stable-Baselines3
  (checked with the package blocked). It also calls `keep_on_fast_cores()` now.
  [compute/fast_cnn.py](compute/fast_cnn.py) keeps the Stable-Baselines3 wrapper.
- **Seen: the benchmark's CPU row was 2 to 3 updates/s at batch 32 today**, against 48 to 54
  yesterday. Three stuck processes from another project were using a full core each at the time,
  and changing PyTorch's thread count made no difference. The GPU rows were normal (182 to 199 and
  814 to 831 updates/s at batch 32, 370 at batch 256). To re-test once those processes are gone.
- **Found: the training Python (`.venv-gpu`) sits inside the repo folder.** It moves to a place
  outside every git folder before teammates' code runs here (Alon's decision).
- **WSL test folder deleted** (`~/mario-wsl-test` inside the Ubuntu WSL system).

## 2026-11-13
- **Node measured.** Everything is in [compute/hardware.md](compute/hardware.md). ROCm 10.1 trains
  on native Windows, so no WSL2.
- **Decision: no SSH for the team.** Jobs reach this PC through the repo listener only. A key would
  let its holder run any program here, and with a listener nobody needs to log in.
- **Found: the GPU is slow on the tutorial CNN** (about 160 DQN updates/s against 558 on the GTX
  1080). AMD's library is slow on the two strided convolutions.
  [compute/fast_cnn.py](compute/fast_cnn.py) rewrites them in an equivalent form: same outputs,
  about 780 updates/s. To propose for `public/project/` in a PR.
- **Found: Windows sometimes moves long jobs to the 8 slow cores**, which halves the speed. Every
  script that runs here must call `keep_on_fast_cores()` (in
  [compute/mario_smoke_test.py](compute/mario_smoke_test.py)) in every process.
- **Setup differs from the pin:** Python 3.14.3 instead of 3.13, and the venv is named `.venv-gpu`.
  Exact packages are in [compute/pip-freeze-venv-gpu.txt](compute/pip-freeze-venv-gpu.txt).
- **Next:** agree the listener conditions with Baruh, open the PR for `fast_cnn.py`, then training
  scripts.
- **Decision: stay on the regular gaming driver** (Adrenalin 26.10.1). AMD's dedicated "Adrenalin
  Edition for ROCm 10.1" package (26.10.41.05) is older, and ROCm runs on the one installed.
- **Checked: Linux under WSL2 is slower, not faster.** Tested like for like with ROCm 10.1 on both
  sides (it works under WSL on this Windows 10 host; AMD's pages disagree on whether Windows 10 is
  covered). Same slow first layer with the same "naive" method, same emulator speed per environment,
  but GPU calls cost about nine times more and PPO training is about 30% slower. Native Windows
  stays the training setup. Numbers are in [compute/hardware.md](compute/hardware.md), note 7.
- **Training is CPU-heavy.** A 16-environment PPO run uses 13 to 15% of the GPU. The emulators set
  the pace: about 3,200 agent steps/s is this CPU's ceiling with 24 emulators.
- Workspace created.
