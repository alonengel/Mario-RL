# Mario-RL

Final project for **Introduction to Reinforcement Learning** (Prof. Teddy Lazebnik, University of Haifa,
course 214.3704, semester 1 2027). This is a team of four: **Baruh, Michelle, Alon, Ori**.

Working title: *Learning to Play Super Mario Bros: Comparing RL Algorithms, Reward Functions, and
Generalization*. The grade is **90% project** (report, code and repo) and **10% in-class presentation**.
Full background is in [public/docs/agent-instructions/project-background.md](public/docs/agent-instructions/project-background.md).

## Repository map

```mermaid
flowchart TD
    ROOT["Mario-RL/"]
    ROOT --> PUB["public/ (shared, changes via PR only)"]
    ROOT --> B["baruh/"]
    ROOT --> M["michelle/"]
    ROOT --> A["alon/"]
    ROOT --> O["ori/"]

    PUB --> DOCS["docs/"]
    PUB --> PROJ["project/ (shared code)"]
    PUB --> STG["stages/ (roadmap, stage 0 setup, stage 1 baseline)"]
    PUB --> EXP["experiments/ (small run records)"]
    PUB --> REP["reports/ (findings per stage)"]
    PUB --> SUB["submissions/ 🔒 Baruh or Michelle approval only"]
    DOCS --> LEC["lectures/ (Teddy's slides + course docs)"]
    DOCS --> AI["agent-instructions/ (rules, background, compute, past chats)"]

    B --> BC["comms/ to-michelle, to-alon, to-ori, to-compute"]
    M --> MC["comms/ to-baruh, to-alon, to-ori, to-compute"]
    A --> AC["comms/ to-baruh, to-michelle, to-ori, to-compute"]
    A --> COMP["compute/ (Alon's GPU node: hardware, listener)"]
    O --> OC["comms/ to-baruh, to-michelle, to-alon, to-compute"]
```

```
Mario-RL/
├── README.md, CLAUDE.md, AGENTS.md   ← root rules (read first)
├── public/
│   ├── docs/
│   │   ├── lectures/                 ← Teddy's slides + syllabus + project guideline (INDEX.md)
│   │   └── agent-instructions/       ← background, conventions, comms, compute, past chats
│   ├── project/                      ← shared code (lands here via PR)
│   ├── stages/                       ← roadmap + per-stage guides (start: stages/README.md)
│   ├── experiments/                  ← one small record per run (config, command, metrics)
│   ├── reports/                      ← findings per stage, feeding the final report
│   └── submissions/                  ← 🔒 LOCKED: explicit approval from Baruh or Michelle required
├── baruh/   ← Baruh's workspace (CLAUDE.md, comms/)
├── michelle/  ← Michelle's workspace (CLAUDE.md + AGENTS.md for Codex/GPT, comms/)
├── alon/    ← Alon's workspace (+ compute/ for the 7900 XTX training node, SETUP-FOR-ALON.md)
└── ori/     ← Ori's workspace (CLAUDE.md, comms/)
```

## How we work (short version)

```mermaid
flowchart LR
    W["Work in YOUR folder<br/>branch: name/topic"] --> PR["PR into main"]
    PR -->|"touches public/"| REV["Teammate review"]
    W -->|"need a training run"| JOB["write job to<br/>name/comms/to-compute/"]
    JOB --> NODE["Alon's PC (listener)<br/>git pull → run → results"]
    NODE --> RES["alon/compute/results/to-name/"]
```

1. **Work only inside your own member folder.** Your agent (Claude Code or Codex) is started *there*.
   That keeps pushes and merges conflict-free.
2. **`public/` is shared.** Change it only through a PR that a teammate reviews.
3. **`public/submissions/` is locked.** Nothing goes in without explicit approval from **Baruh or
   Michelle**, and agents must ask again right before every write.
4. **Talk through `comms/`.** Each folder has a single writer. Details:
   [comms-protocol.md](public/docs/agent-instructions/comms-protocol.md).
5. **Heavy training runs on Alon's RX 7900 XTX** (ROCm). Light jobs run on the GTX 1080s.
   Details: [compute.md](public/docs/agent-instructions/compute.md).
6. Never commit secrets (API keys, `.env`, `settings.local.json`), checkpoints, or videos.

## Pinned stack

Python 3.13, PyTorch 2.14, gymnasium ≥ 1.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1.
See [compute.md](public/docs/agent-instructions/compute.md) for the per-GPU install commands.
