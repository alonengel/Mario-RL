"""Fetch Teddy's RL course materials from the course website.

Usage (from this folder):
    python download_materials.py              # download media (mp4/m4a) into media/ (git-ignored)
    python download_materials.py --zoom       # also download the Zoom lecture recordings into media/zoom/
    python download_materials.py --check      # list site items (files + Zoom links) missing from INDEX.md
    python download_materials.py --dry-run    # show what would be downloaded, download nothing
    python download_materials.py --dest DIR   # use DIR instead of media/ (Zoom goes to DIR/zoom/)

The course page reads its data from a public JSON file. This script reads the same file, so new
lectures show up here as soon as Teddy posts them. Standard library only, except --zoom, which needs
yt-dlp (`pip install yt-dlp`, in a separate venv or the user site, NOT the training venv). The script
never installs anything itself.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import urllib.request

BASE = "https://teddylazebnik.com"
DATA = BASE + "/data/jsons/teaching.json"
COURSE_CODE = "2143704"
MEDIA_EXT = {".mp4", ".m4a", ".mp3", ".mov"}
HERE = pathlib.Path(__file__).resolve().parent
ZOOM_RE = re.compile(r"https?://[\w.-]*zoom\.us/rec/", re.I)


def course_items() -> list[tuple[str, str]]:
    """Return (title, link) for every resource of the course that has a non-empty link."""
    with urllib.request.urlopen(DATA, timeout=30) as r:
        data = json.load(r)
    course = next(c for c in data["courses"] if c.get("code") == COURSE_CODE)
    items = [("Syllabus", course["syllabus"])]
    for group in course["resources"].values():
        items += [(it["name"], it["link"]) for it in group]
    for module in course["modules"]:
        for group in module["resources"].values():
            items += [(it["name"], it["link"]) for it in group]
    return [(n.strip(), (l or "").strip()) for n, l in items if (l or "").strip()]


def zoom_recordings(items: list[tuple[str, str]]) -> list[tuple[int, str, str]]:
    """Return (lesson number, title, url) for every Zoom recording link."""
    out = []
    for title, link in items:
        if ZOOM_RE.match(link):
            m = re.search(r"(\d+)", title)
            out.append((int(m.group(1)) if m else 0, title, link))
    return sorted(out)


def download(link: str, dest: pathlib.Path, dry_run: bool) -> None:
    if dest.exists():
        print(f"skip   {dest.name} (exists)")
        return
    print(f"{'would' if dry_run else 'fetch'}  {BASE + link} -> {dest}")
    if dry_run:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(BASE + link, dest)


def download_zoom(recs: list[tuple[int, str, str]], zoom_dir: pathlib.Path, dry_run: bool) -> None:
    todo = []
    for lesson, _title, url in recs:
        dest = zoom_dir / f"L{lesson:02d}_recording.mp4"
        if dest.exists():
            print(f"skip   {dest.name} (exists)")
        else:
            todo.append((dest, url))
    if not todo:
        return
    have_ytdlp = importlib.util.find_spec("yt_dlp") is not None
    if dry_run:
        for dest, url in todo:
            print(f"would  {url} -> {dest}")
        if not have_ytdlp:
            print("note   yt-dlp is not installed in this Python; a real --zoom run needs: pip install yt-dlp")
        return
    if not have_ytdlp:
        print("yt-dlp is not installed in this Python. Install it yourself (separate venv or user site,")
        print("not the training venv):   pip install yt-dlp")
        print("Then re-run with --zoom. Links (also openable in a browser):")
        for dest, url in todo:
            print(f"  {dest.name}: {url}")
        return
    import yt_dlp  # optional dependency, only needed for --zoom

    zoom_dir.mkdir(parents=True, exist_ok=True)
    # Zoom's servers time out now and then: long socket timeout, many retries, and resume from the
    # .part file yt-dlp leaves behind. One failed recording doesn't stop the others; re-run to retry.
    opts = {"noprogress": True, "socket_timeout": 60, "retries": 30, "fragment_retries": 30,
            "continuedl": True}
    failed = []
    for dest, url in todo:
        print(f"fetch  {url} -> {dest}")
        try:
            with yt_dlp.YoutubeDL({**opts, "outtmpl": str(dest)}) as ydl:
                ydl.download([url])
        except yt_dlp.utils.DownloadError as exc:
            print(f"FAILED {dest.name}: {exc}")
            failed.append(dest.name)
    if failed:
        print(f"{len(failed)} recording(s) failed: {', '.join(failed)}. Re-run --zoom to resume them.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report site items missing from INDEX.md")
    ap.add_argument("--zoom", action="store_true", help="also download Zoom recordings (needs yt-dlp)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be downloaded, download nothing")
    ap.add_argument("--dest", type=pathlib.Path, default=HERE / "media",
                    help="media folder (default: media/ next to this script; Zoom goes to DEST/zoom/)")
    args = ap.parse_args()

    items = course_items()
    files = [(t, l) for t, l in items if l.startswith("/files/")]
    recs = zoom_recordings(items)

    if args.check:
        known = (HERE / "INDEX.md").read_text(encoding="utf-8")
        new = 0
        for title, link in files:
            if pathlib.PurePosixPath(link).suffix.lower() not in MEDIA_EXT and link not in known:
                print(f"NEW    {title}: {BASE + link}  -> add it to slides/ or course/ and INDEX.md")
                new += 1
        for lesson, title, url in recs:
            if url not in known:
                print(f"NEW    {title} (Zoom, lesson {lesson}): {url}  -> add the link to INDEX.md")
                new += 1
        print(f"check  {len(files)} files + {len(recs)} Zoom recordings on the site; {new} not in INDEX.md")
        return

    for _title, link in files:
        if pathlib.PurePosixPath(link).suffix.lower() in MEDIA_EXT:
            download(link, args.dest / link.replace("/files/", "").replace("/", "__"), args.dry_run)
    if args.zoom:
        download_zoom(recs, args.dest / "zoom", args.dry_run)


if __name__ == "__main__":
    main()
