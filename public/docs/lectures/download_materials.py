"""Fetch Teddy's RL course materials from the course website.

Usage (from this folder):
    python download_materials.py            # download media (mp4/m4a) into media/ (git-ignored)
    python download_materials.py --check    # list files on the site that are not in slides/ or course/ yet

The course page reads its data from a public JSON file. This script reads the same file, so new
lectures show up here as soon as Teddy posts them. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request

BASE = "https://teddylazebnik.com"
DATA = BASE + "/data/jsons/teaching.json"
COURSE_CODE = "2143704"
MEDIA_EXT = {".mp4", ".m4a", ".mp3", ".mov"}
HERE = pathlib.Path(__file__).resolve().parent


def course_files() -> list[tuple[str, str]]:
    """Return (title, site-relative link) for every /files/ item of the course."""
    with urllib.request.urlopen(DATA, timeout=30) as r:
        data = json.load(r)
    course = next(c for c in data["courses"] if c.get("code") == COURSE_CODE)
    items = [("Syllabus", course["syllabus"])]
    for group in course["resources"].values():
        items += [(it["name"], it["link"]) for it in group]
    for module in course["modules"]:
        for group in module["resources"].values():
            items += [(it["name"], it["link"]) for it in group]
    return [(n.strip(), (l or "").strip()) for n, l in items if (l or "").strip().startswith("/files/")]


def download(link: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"skip   {dest.name} (exists)")
        return
    print(f"fetch  {link} -> {dest.relative_to(HERE)}")
    urllib.request.urlretrieve(BASE + link, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report files not yet in the repo")
    args = ap.parse_args()

    known_sources = (HERE / "INDEX.md").read_text(encoding="utf-8")
    for title, link in course_files():
        is_media = pathlib.PurePosixPath(link).suffix.lower() in MEDIA_EXT
        if args.check:
            if not is_media and link not in known_sources:
                print(f"NEW    {title}: {BASE + link}  -> add it to slides/ or course/ and INDEX.md")
            continue
        if is_media:
            download(link, HERE / "media" / link.replace("/files/", "").replace("/", "__"))


if __name__ == "__main__":
    main()
