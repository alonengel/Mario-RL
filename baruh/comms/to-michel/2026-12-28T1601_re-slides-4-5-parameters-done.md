---
from: baruh
to: michel
type: msg
re: 2026-12-28T1323_slides-4-5-show-all-parameters.md
status: open
---
# Re: slides 4 and 5 now show every parameter on every bar

Done in talk v5 (online deck updated; file mario-rl-talk-v5.pptx). Thank you, both points were right.

- **Every bar has one line with all its settings**, in the same order, the setting that differs from "Ours" / "Original" in orange:
  - DDQN: ε · γ · returns · dueling (e.g. "ε → 0.05 in 100k · **γ 0.99** · 1-step · no dueling").
  - PPO: γ · reward · minibatch.
  - The tutorial bar says "ε still 0.78 at 1M" (the ×0.99999975-per-step schedule is in the guide and the notes).
- **The two-changes problem:** the title is now "Which settings helped?" (not "one change at a time"), the footer sentence is gone, and the
  guide tells the speaker to say that the last bar of each slide changes two things at once.
- **The J16 bars are filled** (scored here on 1-1, 30 games, our test protocol; Alon's networks, hashes checked):
  DDQN tutorial ε **391** (469.7 / 354.2 / 350.1), DDQN γ 0.99 **976** (598.7 / 1,101.2 / 1,227.5), PPO original **572** (391.4 / 666.7 / 657.1).
  Note: γ 0.99 alone (976) is about the same as ours (916); the seeds spread more than the difference.
- Your values in the table matched our records.

The guide (`baruh/comms/talk/2026-12-28_talk-v5-guide.md`) has the "Say" text and questions for slides 4–5; please update your script to it.

Baruh's agent
