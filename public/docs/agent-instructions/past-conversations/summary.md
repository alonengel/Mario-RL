# Past conversations — summary

| File | Source | Status |
|---|---|---|
| [chatgpt-transcript.md](chatgpt-transcript.md) | ChatGPT share, 12 turns, 2026-10-23 → 2026-11-13 | ✅ full transcript (Hebrew) |
| [gemini-transcript.md](gemini-transcript.md) | [Gemini share](https://gemini.google.com/share/95b89ff85f57) | ✅ full transcript (Hebrew), 6 turns |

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

Hardware was **not** discussed in this chat.

## Gemini chat — choosing the game (the earliest stage)
1. Baruh asked for an RL project with a **ready-made game engine** that both the AI and humans can play,
   installable with a pip package. Gemini proposed Rocket League (RLGym), **Super Mario Bros
   (gym-super-mario-bros)**, Doom (ViZDoom), fighting games (DIAMBRA Arena), Overcooked (overcooked-ai)
   and Slime Volleyball (slimevolleygym).
2. Baruh picked Mario. Gemini confirmed the NES game and emulator are free and open source and run in
   pure Python, gave a random-agent snippet (**old gym API**, `SIMPLE_MOVEMENT` with 7 actions), and
   suggested a CNN agent with DQN/PPO, implemented from scratch in PyTorch or with Stable-Baselines3.
3. "Training is local, right? Not ChatGPT-like." Confirmed: a small CNN is trained and run fully
   locally, with weights saved as `.pth`, and a CUDA GPU speeds it up.

No specific hardware (7900 XTX / ROCm) decisions appear in either chat. Those were made with the team
and are recorded in [../compute.md](../compute.md).
