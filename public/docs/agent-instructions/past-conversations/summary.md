# Past conversations — summary

| File | Source | Status |
|---|---|---|
| [chatgpt-transcript.md](chatgpt-transcript.md) | ChatGPT share, 12 turns, 2026-10-23 → 2026-11-13 | ✅ full transcript (Hebrew) |
| [gemini-transcript.md](gemini-transcript.md) | [Gemini share](https://gemini.google.com/share/95b89ff85f57) | ⏳ TODO: the share page is JS-only and has to be pasted manually |

## ChatGPT chat — "Researching a course project"
How the project was chosen, in order:
1. Baruh asked it to research the course site and the project (time, ideas). It could not read the
   site, so it gave generic ideas (LunarLander DQN vs PPO, driving, robot arm, maze).
2. With `final_project.pdf` attached, it extracted the requirements (see project-background.md). It
   noted that the PDF has **no due date** and **no minimum number of algorithms**.
3. "4 students": it suggested traffic-light control (100–150 team-hours).
4. "A game with an existing engine": Unity ML-Agents, PettingZoo, HighwayEnv, ALE.
5. "What about Super Mario": it rated this one of the best ideas. Environment gym-super-mario-bros,
   PyTorch tutorial as reference, focus on generalization and sample efficiency. **Main risk: compute
   (learning from pixels).**
6. "We chose Mario, build a work plan": the 6-week plan now in
   [../project-background.md](../project-background.md) (DQN vs PPO, reward shaping, 1-1 → 1-2
   generalization, ≥ 3 seeds, Random/Always-Right baselines, roles Env/DQN/PPO/Eval, week-1 install
   feasibility check, fallback scope).

Hardware was **not** discussed in this chat. That discussion is expected to be in the Gemini chat.

## Gemini chat
Not captured yet. When it is pasted into `gemini-transcript.md`, add its summary here, especially any
hardware or compute decisions (7900 XTX / ROCm).
