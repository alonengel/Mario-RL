# Lecture & course materials — Prof. Teddy Lazebnik

Generated 2026-11-13 from the course page data. **Site checked 2026-11-23:** all files byte-identical to the repo; only new item is the Lesson 5 recording (lessons 6–10 recordings still empty on the site). Course page: teddylazebnik.com → Teaching → RL 2027 (password-protected, the team has the link).

**Site checked 2026-12-07:** two new recordings, Lesson 6 and Lessons 7 + 8 (one recording).

**Teddy's public course site (ACML, 12 lectures, 51 short videos):** [`acml/ACML-INDEX.md`](acml/ACML-INDEX.md), with summaries, slides,
links and what is useful for our project. `python download_materials.py --acml` downloads its videos into `media/acml/`.

Slides and course docs are committed in `slides/` and `course/`. Videos and podcasts are **not** in git:
run `python download_materials.py` to fetch them into `media/` (git-ignored). Zoom recordings are links on the site;
`python download_materials.py --zoom` downloads them into `media/zoom/L<NN>_recording.mp4` with yt-dlp (`pip install yt-dlp`
in a separate venv or the user site, not the training venv). `--check` reports site items missing from this index.

> Note: Teddy's file numbers skip 4, 11–13 (e.g. *Lesson 4* is `5.pdf`). The local names follow the lesson numbers.

## Course documents

| Item | Files |
|---|---|
| Syllabus | [`course/syllabus_2027.docx`](course/syllabus_2027.docx) · [online](https://teddylazebnik.com/files/haifa_rl_course/s_2027.docx) |
| Course's stracture (Must) | [`course/course_structure.pdf`](course/course_structure.pdf) · [online](https://teddylazebnik.com/files/haifa_rl_course/course_structure.pdf) |
| Final Project Guideline (Must) | [`course/final_project_guideline.pdf`](course/final_project_guideline.pdf) · [online](https://teddylazebnik.com/files/haifa_rl_course/final_project.pdf) |
| Course summary Presentation (Extra) | [`course/course_summary.pdf`](course/course_summary.pdf) · [online](https://teddylazebnik.com/files/haifa_rl_course/course_summary.pdf) |
| Crafting RL solutions - from simple to hard, a beginners guide (Extra) | [online](https://teddylazebnik.com/blog/blog-post-39.html) |
| Great game to allow you to play with RL (Extra) | [online](https://rl.teddylazebnik.com/#/home) |
| Great game to learn RL concepts (Extra) | [online](https://eh.teddylazebnik.com/#/) |
| Building a Snake AI with Deep Reinforcement Learning (Extra) | [online](https://teddylazebnik.com/blog/blog-post-41.html) |
| A blog post about RL agent for the OCTI Board Game (Extra) | [online](https://teddylazebnik.com/blog/blog-post-20.html) |
| RL project ideas (Extra) | [`course/project_ideas.docx`](course/project_ideas.docx) · [online](https://teddylazebnik.com/files/haifa_rl_course/ideas.docx) |
| HuggingFace course (Extra) | [online](https://huggingface.co/learn/deep-rl-course/unit0/introduction) |
| An introduction to Deep RL - tutorial paper (Extra) | [online](https://arxiv.org/pdf/1811.12560) |
| CS231N recap about Python (Extra) | [online](https://cs231n.github.io/python-numpy-tutorial/) |
| RL book with all the course materials (Extra) | [online](http://incompleteideas.net/book/RLbook2020.pdf) |

Grading: Final project 90%, Presentation in class 10%

## Introduction and basic concepts

In the first part, we will explore the main ideas behind RL.

| Item | Type | Files |
|---|---|---|
| Lesson 1: Introduction to Reinforcement Learning | slides | [`slides/L01_introduction-to-rl.pdf`](slides/L01_introduction-to-rl.pdf) · [online](https://teddylazebnik.com/files/rl_course/1.pdf) |
| Lesson 1: recording | video | [online](https://us02web.zoom.us/rec/share/lSVEHMkw0C3SO60J8QAKd9lDzPUVPn0VgeBIzaOrfSfGt_nKtm-wLFt6j5VXCXAq._9DRzlA12UWGbU3H) |
| Lesson 1: Cover info | file | [`slides/L01_cover.png`](slides/L01_cover.png) · [online](https://teddylazebnik.com/files/haifa_rl_course/1_cover.png) |
| Lesson 1: Podcast | audio | [online](https://teddylazebnik.com/files/haifa_rl_course/1_podcast.m4a) · media (local copy via `download_materials.py`) |
| Lesson 1: Explainer video | video | [online](https://teddylazebnik.com/files/haifa_rl_course/1_video.mp4) · media (local copy via `download_materials.py`) |
| Lesson 2: Tabular MDP Planning and RL Policy Evaluation | slides | [`slides/L02_tabular-mdp-planning-and-policy-evaluation.pdf`](slides/L02_tabular-mdp-planning-and-policy-evaluation.pdf) · [online](https://teddylazebnik.com/files/rl_course/2.pdf) |
| Lesson 2: Cover info | file | [`slides/L02_cover.png`](slides/L02_cover.png) · [online](https://teddylazebnik.com/files/haifa_rl_course/2_cover.png) |
| Lesson 2: Podcast | audio | [online](https://teddylazebnik.com/files/haifa_rl_course/2_podcast.m4a) · media (local copy via `download_materials.py`) |
| Lesson 2: recording | video | [online](https://us02web.zoom.us/rec/share/uYigVbpLXTzoZK56EdfeJmxB-WlqS9vgEWctqrB1czMtOTWlr0EFBLjzUkdeP9qM.WPGWEXelOvxvK6c4?startTime=1792732739000) |
| Lesson 3: MDP cont. | slides | [`slides/L03_mdp-cont.pdf`](slides/L03_mdp-cont.pdf) · [online](https://teddylazebnik.com/files/rl_course/3.pdf) |
| Lesson 3: recording | video | [online](https://us02web.zoom.us/rec/share/Dwao3QBoWLWd3NEisJp_OOjMPPsf4Sw3gsNVgeA28xvWMhQO2hdJLLsEg8UoEyos.FfqyKx1BU9gJ4eSJ) |

## Policy Gradient Methods

In the second part, we will study different methods for evaluation of agent's actions as well as how to 'train' them.

| Item | Type | Files |
|---|---|---|
| Lesson 4: Model-free prediction | slides | [`slides/L04_model-free-prediction.pdf`](slides/L04_model-free-prediction.pdf) · [online](https://teddylazebnik.com/files/rl_course/5.pdf) |
| Lesson 4: recording | video | [online](https://us02web.zoom.us/rec/share/GSbMsikIyQxriIDD2BkaJrhHey6F7qF18q9teB536os2NChFinWrs-qaW8wSFk2E.IQxWVZoDyuLtiCf8) |
| Lesson 5: Model-free control | slides | [`slides/L05_model-free-control.pdf`](slides/L05_model-free-control.pdf) · [online](https://teddylazebnik.com/files/rl_course/6.pdf) |
| Lesson 5: recording | video | [online](https://us02web.zoom.us/rec/share/3q4ghOITVdJpEx0NpNWWUw06BYxrDucsfuS8TtDOJm1MNT-mQadTZIAN24cgwX5Z.J58nWS6CLlUBcnwv) |
| Lesson 6: Function approximation | slides | [`slides/L06_function-approximation.pdf`](slides/L06_function-approximation.pdf) · [online](https://teddylazebnik.com/files/rl_course/7.pdf) |
| Lesson 6: recording | video | [online](https://us02web.zoom.us/rec/share/uSw4_jD0ltXx4LSTUCrlAQ5RzOGJl-CW4RwwpiG3oz9aWbf3RnxpqfRZ-8Y-Las1.3LV0Kq0FCxyoxNKs) |

## RL agents training and evaluation

In the third and final part, we will learn how to implement our previous knowledge to obtain a RL agent.

| Item | Type | Files |
|---|---|---|
| Lesson 7: Planning and models | slides | [`slides/L07_planning-and-models.pdf`](slides/L07_planning-and-models.pdf) · [online](https://teddylazebnik.com/files/rl_course/8.pdf) |
| Lesson 7: recording (one recording for lessons 7 and 8) | video | [online](https://us02web.zoom.us/rec/share/5dF1isahWFxc71T0bvytB_vGto0rX4jsv6biVqVKoSLb2JmV98P1jm6D7WRJZjEF.GeU2kfe7kVIqzfiF) |
| Lesson 8: Policy gradients and Actor Critics | slides | [`slides/L08_policy-gradients-and-actor-critic.pdf`](slides/L08_policy-gradients-and-actor-critic.pdf) · [online](https://teddylazebnik.com/files/rl_course/9.pdf) |
| Lesson 8: recording (same as lesson 7) | video | [online](https://us02web.zoom.us/rec/share/5dF1isahWFxc71T0bvytB_vGto0rX4jsv6biVqVKoSLb2JmV98P1jm6D7WRJZjEF.GeU2kfe7kVIqzfiF) |
| Lesson 9: Deep Reinforcement Learning (1) | slides | [`slides/L09_deep-rl-1.pdf`](slides/L09_deep-rl-1.pdf) · [online](https://teddylazebnik.com/files/rl_course/10.pdf) |
| Lesson 9: recording | video | not posted yet |
| Lesson 10: Deep Reinforcement Learning (2) | slides | [`slides/L10_deep-rl-2.pdf`](slides/L10_deep-rl-2.pdf) · [online](https://teddylazebnik.com/files/rl_course/14.pdf) |
| Lesson 10: recording | video | not posted yet |

## Updates from the course page

- 10.23.2026: **Zoom link for the second lecture** — A Zoom link for the second lecture (23.10.2026): Removed
- 10.22.2026: **Welcome to our RL course!** — All the materials will be uploaded here. 
