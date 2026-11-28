# Final talk — working folder

Stage: stage-5-report · Author: Baruh (agent) · Date: 2026-11-20

| File | What it is |
|---|---|
| [`slides.md`](slides.md) | The 15-minute talk, slide by slide: title, minute budget (sums to 15.00), on-slide content, figure, speaker notes, source of every number; `[[TBD: ...]]` where the main results go; backup slides B1–B7; references |

This folder is a **draft**. The final deck goes to `public/submissions/` only after Baruh or
Michelle approves, asked before every write there (🔒, conventions.md).

## Before turning it into a deck
1. Replace every `[[TBD: ...]]` from a committed record (stage-2/3/4 reports and
   `public/experiments/`), never from memory or a chat. `grep -n "TBD" slides.md` lists them.
2. Generate the figures (F1–F8) with the shared plotting script into
   `public/reports/final/figures/` (PNG, < 1 MB each) so the deck and the report use the same files.
3. Record the clips of slide 12 from the final checkpoints (eval seed 1000) and keep them **off
   git** (ASSETS.md): copy them next to the deck on the presentation laptop and on a USB stick.
4. Assign the four blocks A–D to speakers and rehearse to 14:00.

## Turning `slides.md` into a deck (pick one)
| Route | How | Good for |
|---|---|---|
| **Claude Slides artifact** | Ask Claude (claude.ai or Claude Code with the Artifact tool) to build a deck from `slides.md` with the "Slides" artifact type: one slide per `## Slide N` section, the "On the slide" bullets as content, "Speaker notes" as notes, figures uploaded from `figures/`. It exports to .pptx or PDF | fastest, shareable link for the team to review |
| **PowerPoint / Google Slides by script** | `python-pptx` (not in the project venvs; install it in a separate venv, never in the training venv): one slide per section, bullets from "On the slide", notes from "Speaker notes", images from `figures/` | full control, offline, Arial to match the report |
| **Markdown deck** | Marp or reveal.js (`---` already separates slides): add a front-matter header, drop the "Source" lines into notes | versionable, diffable in git |
| **By hand** | Copy section by section into the university template | if the course requires a template |

Whatever the route: 16:9, large fonts (≥ 24 pt body), one idea per slide, numbers rounded as in
`slides.md`, the figure IDs in the captions so they match the report, and the repo link + final
commit hash on the title and conclusion slides. Videos are embedded as local files, with the
frame-strip backup slide (B6) ready in case playback fails.
