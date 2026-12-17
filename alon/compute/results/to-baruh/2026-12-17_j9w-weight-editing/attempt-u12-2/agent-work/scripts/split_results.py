"""Split a workflow result JSON into one markdown file per analyst: python split_results.py RAW OUTDIR"""
import json
import sys
from pathlib import Path

raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for r in raw["result"]:
    key = r.get("key", "unknown")
    lines = [f"# {key}\n"]
    if "error" in r:
        lines.append("ERROR: " + r["error"])
    for field in ("summary", "mechanism"):
        if field in r:
            lines.append(f"## {field}\n{r[field]}\n")
    for i, e in enumerate(r.get("proposed_edits", [])):
        lines.append(f"## edit {i + 1}: {e.get('name')}  (confidence {e.get('confidence')})")
        for f in ("exact_change", "rationale", "offline_check", "expected_effect", "risks"):
            lines.append(f"### {f}\n{e.get(f)}\n")
    if "open_questions" in r:
        lines.append(f"## open questions\n{r['open_questions']}\n")
    if "files" in r:
        lines.append("## files\n" + "\n".join(r["files"]))
    p = out / f"{key}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(p, len(p.read_text(encoding="utf-8")))
