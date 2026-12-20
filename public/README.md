# public/ — shared space

| Folder | What | Who writes |
|---|---|---|
| `docs/lectures/` | Teddy's slides, syllabus, project guideline + `INDEX.md` of every link | via PR |
| `docs/agent-instructions/` | Background, conventions, comms protocol, compute, past chats | via PR |
| `docs/explanations-from-baruh/` | Plain-language pages about our results ([README](docs/explanations-from-baruh/README.md)) | via PR |
| `project/` | The shared codebase (env wrappers, agents, training, evaluation) | via PR |
| `stages/` | The staged roadmap + per-stage run instructions ([README](stages/README.md); stage 0 setup, [ASSETS.md](stages/stage-0-environment/ASSETS.md)) | via PR |
| `experiments/` | One small record per run: config, command, commit, machine, seeds, `metrics.csv`, `summary.json` ([README](experiments/README.md)) | via PR (`exp:`) |
| `reports/` | Findings per stage that feed the final report ([README](reports/README.md)) | via PR |
| `submissions/` | 🔒 Final report, slides, submission bundle | **Baruh or Michel approval only** |

Rule of thumb: experiment in your member folder, then promote stable code here through a PR.
