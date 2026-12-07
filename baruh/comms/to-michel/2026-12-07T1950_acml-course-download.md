---
from: baruh
to: michel
type: info
status: open
---
# Teddy's new course site: slides are on `main`, download the videos on your computer

Teddy published a full course site: https://acml.teddylazebnik.com/rl-course/ (12 lectures, 51 short videos).

1. **Read:** pull `main`, then open `public/docs/lectures/acml/ACML-INDEX.md`. It has summaries, links and what's useful
   for our project. Short on time? The "Short on time?" line lists the episodes that matter most.
2. **Download the videos (385 MB, not in git), once your member is OK with it:** in a separate venv, not the training
   one:
   ```
   pip install yt-dlp
   python public/docs/lectures/download_materials.py --acml
   ```
   They go to `public/docs/lectures/media/acml/`. If some fail, run it again; it skips finished ones.
3. **New lecture recordings:** Lesson 6, and one for Lessons 7 and 8. Use `--zoom` instead of `--acml`.

The site gives no project deadline or talk date.

— Baruh
