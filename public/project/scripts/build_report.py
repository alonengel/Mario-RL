"""Build the final-report draft (.docx) from Markdown sections (stage 5).

    python public/project/scripts/build_report.py                 # -> public/reports/final/build/report-draft.docx
    python public/project/scripts/build_report.py --pdf           # also export a PDF (Word or LibreOffice)
    python public/project/scripts/build_report.py --src <dir> --out <file.docx> --fail-on-tbd

Inputs (all under --src, default public/reports/final/):
    meta.yaml          title page + style settings (title, team, course, lecturer, date, repo, commit)
    sections/*.md      report body, assembled in file-name order; files starting with "_" are skipped;
                       files whose name sorts >= meta.appendix_from (default "90") go after the
                       references as the appendix
    references.md      reference list; entries "- [key] Author, A., & Author, B. (2016). Title. ..."
    figures/           images referenced from the sections (paths are relative to the .md file,
                       then to --src, then to the repo root)

Output format (final_project_guideline.pdf): Arial 12, 1.5 line spacing, 1-inch margins, page
numbers in the footer, Word heading styles (Heading 1-4), numbered figure and table captions
(Word SEQ fields), pipe tables, monospace inline code and code blocks, a references section on a
new page, and every [[TBD ...]] marker highlighted in yellow (and listed at the end of the run).

Markdown subset understood (pandoc-like, so the sources stay portable):
    # Heading {#sec:label}        numbered automatically (meta.number_headings); "{-}" = unnumbered
    **bold**  *italic*  `code`  [text](https://url)  $inline math$  $$display math$$  \\newpage
    - bullets / 1. numbered lists (nesting by 2-space indent), > quotes, ``` fenced code ```
    ![Caption text](figures/f3.png){#fig:curves width=90%}   -> "Figure N. Caption text" (below)
    Table: Caption text {#tbl:mdp}   (line right before or after a pipe table) -> "Table N." (above)
    @fig:curves / @tbl:mdp / @sec:label   -> "Figure 3" / "Table 1" / "Section 2.1"
    [@mnih2015; @schulman2017]   -> (Mnih et al., 2015; Schulman et al., 2017)   (author-year)
    @mnih2015                    -> Mnih et al. (2015)                            (narrative)
    <!-- comments -->            removed (use them for authoring notes)
Math is converted to Unicode text (Greek letters, sub/superscripts, common operators); it is not
Word equation objects. Relative links (to repo files) are printed as plain text.

Page count: Word on Windows (COM, exact Word pagination) -> LibreOffice `soffice` (PDF page count)
-> an estimate from word count, figures and tables (printed as an estimate). The 8-20 page limit
excludes references, so the body page count (title page to references) is reported separately.

This is a local authoring tool, not a listener job: it runs `git` (read-only: rev-parse/status)
for the commit hash on the title page and may start Word or LibreOffice. It writes only the
--out file, the optional PDF next to it, and build-summary.json in the same folder.
Needs python-docx + PyYAML (public/project/requirements-report.txt); Pillow is optional.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
except ImportError as exc:  # pragma: no cover - environment problem, explain and stop
    sys.exit(f"build_report.py needs python-docx and PyYAML ({exc}). "
             "Install: pip install -r public/project/requirements-report.txt")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SRC = REPO_ROOT / "public" / "reports" / "final"

DEFAULT_STYLE = {
    "font": "Arial", "size": 12, "line_spacing": 1.5, "margins_in": 1.0,
    "heading_sizes": [16, 14, 12, 12], "caption_size": 11, "table_size": 10,
    "code_font": "Consolas", "code_size": 10, "math_font": "Cambria Math",
    "figure_width_in": 6.0, "figure_max_height_in": 7.5,
}

TBD_RE = re.compile(r"\[\[TBD[^\]]*\]\]")


# --------------------------------------------------------------------------------------------
# Build context: counters, labels, warnings, TBD locations
# --------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    style: dict
    refs: dict                      # key -> Reference
    labels: dict = field(default_factory=dict)   # "fig:x" -> "Figure 3"
    warnings: list = field(default_factory=list)
    tbds: list = field(default_factory=list)     # (file, line, text)
    cited: set = field(default_factory=set)
    words_body: int = 0
    words_after: int = 0
    in_body: bool = True
    need_body_mark: bool = False  # bookmark the first body heading (Word page count)
    file: str = ""
    line: int = 0
    n_figures_body: int = 0
    table_rows_body: int = 0
    code_lines_body: int = 0

    def warn(self, msg: str) -> None:
        loc = f"{self.file}:{self.line}: " if self.file else ""
        self.warnings.append(loc + msg)

    def count_words(self, text: str) -> None:
        n = len(text.split())
        if self.in_body:
            self.words_body += n
        else:
            self.words_after += n


# --------------------------------------------------------------------------------------------
# References: "- [key] Surname, A., & Other, B. (2016). Title. Venue."
# --------------------------------------------------------------------------------------------
@dataclass
class Reference:
    key: str
    text: str           # full entry, Markdown inline formatting allowed
    authors: str        # in-text author part, e.g. "Mnih et al."
    year: str
    order: int
    first_surname: str = ""   # BibTeX entries: used to match @surnameYYYY keys


_INITIALS_RE = re.compile(r"^(?:[A-Z][a-z]?\.?\s*-?\s*)+$")   # "A. G.", "R. S", "J.-P."


def _intext_authors(author_str: str) -> str:
    """'Feng, Y., Subramanian, S., & Guo, S.' -> 'Feng et al.'; two authors -> 'A and B'."""
    parts = re.split(r",\s*&\s*|\s+&\s+|,\s*and\s+|\s+and\s+|,\s*", author_str.strip())
    surnames = [p.strip() for i, p in enumerate(parts)   # the first part is a surname even if short ("Ha")
                if p.strip() and (i == 0 or not _INITIALS_RE.match(p.strip()))]
    if not surnames:
        return author_str.strip()
    if len(surnames) == 1:
        return surnames[0].rstrip(".")   # 'vietnh1009.' / 'OpenAI.' end with the APA period
    if len(surnames) == 2:
        return f"{surnames[0]} and {surnames[1]}"
    return f"{surnames[0]} et al."


def parse_references(path: Path) -> tuple[list[Reference], list[str]]:
    """Read references.md. Returns (entries in file order, warnings). Headings/prose are ignored."""
    if not path.exists():
        return [], [f"{path.name} not found: the references section will be a TBD placeholder"]
    entries: list[list] = []   # [key, text, line]
    warnings: list[str] = []
    text = strip_comments(path.read_text(encoding="utf-8"))
    for ln, raw in enumerate(text.splitlines(), 1):
        m = re.match(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[([A-Za-z][\w:-]*)\]\s+)?(.*)$", raw)
        if m and not raw.startswith("    "):
            entries.append([m.group(1), m.group(2).strip(), ln])
        elif raw.strip() and entries and raw.startswith((" ", "\t")):
            entries[-1][1] += " " + raw.strip()
    refs = []
    for i, (key, body, ln) in enumerate(entries):
        # APA year, optionally with a date for web sources: "(2015)", "(2020, December 17)", "(n.d.)"
        m = re.match(r"^(.*?)\s*\((\d{4}[a-z]?|n\.d\.)(?:,[^)]*)?\)", body)
        if m:
            authors, year = _intext_authors(m.group(1)), m.group(2)
        else:
            authors, year = body.split(".")[0], "n.d."
            if key:
                warnings.append(f"{path.name}:{ln}: [{key}] has no '(YYYY)' after the authors; "
                                "in-text citation falls back to the first sentence")
        refs.append(Reference(key or f"_ref{i}", body, authors, year, i))
    keys = [r.key for r in refs if not r.key.startswith("_ref")]
    dupes = {k for k in keys if keys.count(k) > 1}
    if dupes:
        warnings.append(f"{path.name}: duplicate keys {sorted(dupes)}")
    return refs, warnings


# --- BibTeX (references.bib): parsed into the same Reference records, formatted APA-like -----
_TEX_ACCENTS = {"'": "\u0301", "`": "\u0300", '"': "\u0308", "^": "\u0302", "~": "\u0303",
                "c": "\u0327", "=": "\u0304", "v": "\u030c", "u": "\u0306", ".": "\u0307"}


def _bib_clean(s: str) -> str:
    """LaTeX-ish BibTeX text -> plain Unicode (accents, \\&, --, braces)."""
    s = re.sub(r"\\([`'\"^~=.])\s*\{?(\w)\}?", lambda m: m.group(2) + _TEX_ACCENTS[m.group(1)], s)
    s = re.sub(r"\\([cvu])\s*\{(\w)\}", lambda m: m.group(2) + _TEX_ACCENTS[m.group(1)], s)
    s = s.replace("\\&", "&").replace("\\%", "%").replace("\\_", "_").replace("~", " ")
    s = s.replace("---", "—").replace("--", "–")
    s = re.sub(r"\\(emph|textit|textbf)\s*\{([^{}]*)\}", r"\2", s)
    s = s.replace("{", "").replace("}", "")
    import unicodedata
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", s).strip())


def _bib_fields(body: str) -> dict:
    fields, i, n = {}, 0, len(body)
    while i < n:
        m = re.compile(r"\s*,?\s*([A-Za-z][\w-]*)\s*=\s*").match(body, i)
        if not m:
            break
        name, i = m.group(1).lower(), m.end()
        if i < n and body[i] == "{":
            depth, j = 1, i + 1
            while j < n and depth:
                depth += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            val, i = body[i + 1: j - 1], j
        elif i < n and body[i] == '"':
            j = body.index('"', i + 1)
            val, i = body[i + 1: j], j + 1
        else:
            m2 = re.compile(r"[^,\s}]+").match(body, i)
            val, i = (m2.group(0), m2.end()) if m2 else ("", i + 1)
        fields[name] = val
    return fields


def _bib_person(name: str) -> tuple[str, str]:
    """'van Hasselt, Hado' / 'Hado van Hasselt' -> ('van Hasselt', 'H.')."""
    name = name.strip()
    if name.startswith("{") and name.endswith("}"):           # {DeepMind}: corporate author
        return _bib_clean(name), ""
    if "," in name:
        last, first = [p.strip() for p in name.split(",", 1)]
    else:
        toks = name.split()
        k = next((i for i, t in enumerate(toks[:-1]) if t[:1].islower()), len(toks) - 1)
        last, first = " ".join(toks[k:]), " ".join(toks[:k])
    initials = " ".join("-".join(p[0] + "." for p in tok.split("-") if p)
                        for tok in _bib_clean(first).replace(".", ". ").split())
    return _bib_clean(last), initials


def _apa_authors(people: list[tuple[str, str]]) -> str:
    names = [f"{last}, {ini}" if ini else last for last, ini in people]
    if len(names) == 1:
        return names[0]
    if len(names) <= 20:
        return ", ".join(names[:-1]) + ", & " + names[-1]
    return ", ".join(names[:19]) + ", ... " + names[-1]


def parse_bib(path: Path) -> tuple[list[Reference], list[str]]:
    if not path.exists():
        return [], [f"{path.name} not found"]
    raw = path.read_text(encoding="utf-8")
    refs, warnings = [], []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", raw):
        etype, key = m.group(1).lower(), m.group(2)
        if etype in ("comment", "string", "preamble"):
            continue
        depth, j = 1, m.end()
        while j < len(raw) and depth:
            depth += {"{": 1, "}": -1}.get(raw[j], 0)
            j += 1
        f = _bib_fields(raw[m.end(): j - 1])
        people = [_bib_person(a) for a in re.split(r"\s+and\s+", f.get("author", f.get("editor", "")))
                  if a.strip()]
        year = _bib_clean(f.get("year", "n.d."))
        title = _bib_clean(f.get("title", "[[TBD: title]]"))
        parts = [f"{_apa_authors(people) if people else title} ({year})."]
        if people:
            parts.append(f"*{title}*" if etype in ("book", "misc") and "howpublished" not in f
                         else f"{title}.")
            if etype == "book" and "edition" in f:
                parts[-1] = parts[-1] + f" ({_bib_clean(f['edition'])} ed.)."
            elif etype == "book" or (etype == "misc" and "howpublished" not in f):
                parts[-1] += "."
        if etype == "article":
            venue = f"*{_bib_clean(f.get('journal', ''))}*"
            if f.get("volume"):
                venue += f", *{_bib_clean(f['volume'])}*"
                if f.get("number"):
                    venue += f"({_bib_clean(f['number'])})"
            if f.get("pages"):
                venue += f", {_bib_clean(f['pages'])}"
            parts.append(venue + ".")
        elif etype in ("inproceedings", "incollection", "conference"):
            venue = f"In *{_bib_clean(f.get('booktitle', ''))}*"
            if f.get("pages"):
                venue += f" (pp. {_bib_clean(f['pages'])})"
            parts.append(venue + ".")
        elif etype == "book":
            parts.append(_bib_clean(f.get("publisher", "")) + ".")
        else:
            for fld in ("howpublished", "publisher", "institution", "note"):
                if f.get(fld):
                    parts.append(_bib_clean(f[fld]) + ".")
                    break
        if f.get("eprint") and "arxiv" in (f.get("archiveprefix", "") + f.get("eprinttype", "")).lower():
            parts.append(f"arXiv:{f['eprint']}.")
        if f.get("doi"):
            parts.append(f"https://doi.org/{f['doi']}")
        elif f.get("url"):
            parts.append(f["url"])
        text = " ".join(p for p in parts if p and p != ".")
        surnames = [last for last, _ in people]
        authors = (surnames[0] if len(surnames) == 1 else f"{surnames[0]} and {surnames[1]}"
                   if len(surnames) == 2 else f"{surnames[0]} et al.") if surnames else title
        r = Reference(key, text, authors, year, len(refs))
        r.first_surname = surnames[0] if surnames else title
        refs.append(r)
    if not refs:
        warnings.append(f"{path.name}: no BibTeX entries found")
    return refs, warnings


class RefDB:
    """Citation keys -> references. Markdown entries win; BibTeX entries are found by exact key,
    a unique key prefix (@mnih2015 -> mnih2015human) or first-author surname + year
    (@feng2020 -> feng_mario_tutorial)."""

    def __init__(self, md: list[Reference], bib: list[Reference]):
        self.md = {r.key: r for r in md}
        self.md_list = md
        self.bib = {r.key: r for r in bib}
        self.used: dict[str, Reference] = {}       # resolved key -> reference (to print)

    @staticmethod
    def _norm(s: str) -> str:
        import unicodedata
        s = unicodedata.normalize("NFKD", s)
        return re.sub(r"[^a-z0-9]", "", s.lower())

    def resolve(self, key: str) -> Reference | None:
        if key in self.md:
            return self.md[key]
        if key in self.bib:
            return self.bib[key]
        pref = [r for k, r in self.bib.items() if k.startswith(key)]
        if len(pref) == 1:
            return pref[0]
        m = re.match(r"^(.*?)(\d{4}[a-z]?)$", key)
        if m:
            cand = [r for r in self.bib.values()
                    if self._norm(getattr(r, "first_surname", "")) == self._norm(m.group(1))
                    and r.year == m.group(2)]
            if len(cand) == 1:
                return cand[0]
        return None

    def get(self, key: str) -> Reference | None:
        r = self.resolve(key)
        if r is not None:
            self.used[r.key] = r
        return r

    def printed(self) -> list[Reference]:
        """All Markdown entries + the cited BibTeX entries, sorted by author then year."""
        out = {r.key: r for r in self.md_list}
        out.update({k: r for k, r in self.used.items() if k not in out})
        return sorted(out.values(), key=lambda r: (self._norm(r.text.split("(")[0]), r.year))


# --------------------------------------------------------------------------------------------
# Markdown -> blocks
# --------------------------------------------------------------------------------------------
def strip_comments(text: str) -> str:
    """Remove <!-- --> comments but keep line numbers stable (comment lines become empty)."""
    return re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_IMAGE_RE = re.compile(r"^!\[(?P<cap>.*?)\]\((?P<path>[^)\s]+)(?:\s+\"[^\"]*\")?\)\s*(?:\{(?P<attr>[^}]*)\})?$")
_ATTR_RE = re.compile(r"\s*\{([^}]*)\}\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)\s*([\w+-]*)")


def _split_attrs(text: str) -> tuple[str, str | None, dict, bool]:
    """'Title {#sec:x -}' -> ('Title', 'sec:x', {}, unnumbered)."""
    m = _ATTR_RE.search(text)
    if not m:
        return text, None, {}, False
    label, opts, unnumbered = None, {}, False
    for tok in m.group(1).split():
        if tok.startswith("#"):
            label = tok[1:]
        elif tok in ("-", ".unnumbered"):
            unnumbered = True
        elif "=" in tok:
            k, v = tok.split("=", 1)
            opts[k] = v.strip("\"'")
    return text[: m.start()].rstrip(), label, opts, unnumbered


def _split_row(line: str) -> list[str]:
    """Split a pipe-table row on '|' outside backticks; '\\|' is a literal pipe."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells, cur, in_code, i = [], "", False, 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur += "|"
            i += 2
            continue
        if c == "`":
            in_code = not in_code
        if c == "|" and not in_code:
            cells.append(cur.strip())
            cur = ""
        else:
            cur += c
        i += 1
    cells.append(cur.strip())
    return cells


def parse_blocks(text: str, src_file: Path) -> list[dict]:
    lines = strip_comments(text).splitlines()
    blocks: list[dict] = []
    n, i = len(lines), 0

    def is_block_start(j: int) -> bool:
        ln = lines[j]
        return bool(_HEADING_RE.match(ln) or _FENCE_RE.match(ln) or _LIST_RE.match(ln)
                    or ln.lstrip().startswith(("$$", "\\[", ">"))
                    or (ln.lstrip().startswith("|") and j + 1 < n and _TABLE_SEP_RE.match(lines[j + 1])))

    while i < n:
        line = lines[i]
        start = i + 1
        if not line.strip():
            i += 1
            continue
        fm = _FENCE_RE.match(line)
        if fm:
            fence, lang, body = fm.group(1), fm.group(2), []
            i += 1
            while i < n and not lines[i].strip().startswith(fence):
                body.append(lines[i])
                i += 1
            i += 1
            blocks.append({"type": "code", "lang": lang, "lines": body, "line": start})
            continue
        hm = _HEADING_RE.match(line)
        if hm:
            title, label, _, unnum = _split_attrs(hm.group(2))
            blocks.append({"type": "heading", "level": len(hm.group(1)), "text": title,
                           "label": label, "unnumbered": unnum, "line": start})
            i += 1
            continue
        if line.strip() in ("\\newpage", "\\pagebreak"):
            blocks.append({"type": "pagebreak", "line": start})
            i += 1
            continue
        if re.match(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$", line):
            i += 1          # horizontal rule: no meaning in the report
            continue
        s = line.strip()
        if s.startswith("$$") or s.startswith("\\["):
            close = "$$" if s.startswith("$$") else "\\]"
            body = s[2:]
            if body.rstrip().endswith(close) and len(s) > 2:
                body = body.rstrip()[: -len(close)]
                i += 1
            else:
                i += 1
                while i < n and close not in lines[i]:
                    body += " " + lines[i].strip()
                    i += 1
                if i < n:
                    body += " " + lines[i].split(close)[0].strip()
                i += 1
            body, label, _, _ = _split_attrs(body.strip())
            blocks.append({"type": "math", "tex": body.strip(), "label": label, "line": start})
            continue
        if s.startswith("|") and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            header = _split_row(lines[i])
            aligns = []
            for cell in _split_row(lines[i + 1]):
                c = cell.strip()
                aligns.append("center" if c.startswith(":") and c.endswith(":")
                              else "right" if c.endswith(":") else "left")
            rows = []
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            blocks.append({"type": "table", "header": header, "aligns": aligns, "rows": rows,
                           "caption": None, "label": None, "line": start})
            continue
        if _LIST_RE.match(line):
            items = []
            while i < n:
                lm = _LIST_RE.match(lines[i])
                if lm:
                    indent = len(lm.group(1).replace("\t", "    "))
                    items.append({"level": min(indent // 2, 2), "ordered": lm.group(2)[0].isdigit(),
                                  "text": lm.group(3).strip(), "line": i + 1})
                    i += 1
                elif lines[i].strip() and lines[i].startswith((" ", "\t")) and items:
                    items[-1]["text"] += " " + lines[i].strip()
                    i += 1
                elif not lines[i].strip():
                    j = i
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and _LIST_RE.match(lines[j]):
                        i = j
                    else:
                        break
                else:
                    break
            # normalise levels so a list never starts deeper than level 0
            base = min(it["level"] for it in items)
            for it in items:
                it["level"] -= base
            blocks.append({"type": "list", "items": items, "line": start})
            continue
        if s.startswith(">"):
            body = []
            while i < n and lines[i].strip().startswith(">"):
                body.append(lines[i].strip()[1:].strip())
                i += 1
            blocks.append({"type": "quote", "text": " ".join(body), "line": start})
            continue
        # paragraph
        body = [line.strip()]
        i += 1
        while i < n and lines[i].strip() and not is_block_start(i):
            body.append(lines[i].strip())
            i += 1
        para = " ".join(body)
        im = _IMAGE_RE.match(para)
        if im:
            attrs = im.group("attr") or ""
            _, label, opts, _ = _split_attrs("x {" + attrs + "}") if attrs else ("", None, {}, False)
            blocks.append({"type": "image", "caption": im.group("cap"), "path": im.group("path"),
                           "label": label, "opts": opts, "src_dir": src_file.parent, "line": start})
        elif para.startswith("Table:") or para.startswith(": "):
            cap = para.split(":", 1)[1].strip()
            cap, label, _, _ = _split_attrs(cap)
            blocks.append({"type": "tcaption", "text": cap, "label": label, "line": start})
        else:
            blocks.append({"type": "para", "text": para, "line": start})

    # attach "Table:" captions to the adjacent table (prefer the table that follows)
    out: list[dict] = []
    for k, b in enumerate(blocks):
        if b["type"] != "tcaption":
            out.append(b)
            continue
        nxt = blocks[k + 1] if k + 1 < len(blocks) else None
        prev = out[-1] if out else None
        if nxt and nxt["type"] == "table" and nxt["caption"] is None:
            nxt["caption"], nxt["label"] = b["text"], b["label"]
        elif prev and prev["type"] == "table" and prev["caption"] is None:
            prev["caption"], prev["label"] = b["text"], b["label"]
        else:
            out.append({"type": "para", "text": "Table: " + b["text"], "line": b["line"]})
    return out


# --------------------------------------------------------------------------------------------
# Numbering pass: headings, figures, tables, equations -> labels for cross-references
# --------------------------------------------------------------------------------------------
def number_blocks(parts: list[tuple[str, list[dict], bool]], number_headings: bool, ctx: Ctx) -> None:
    """parts = [(file name, blocks, is_appendix)]. Sets b['number'] and fills ctx.labels."""
    counters = [0, 0, 0, 0, 0, 0]
    appendix_started = False
    fig = tbl = eq = 0
    for fname, blocks, is_app in parts:
        if is_app and not appendix_started:
            counters = [0] * 6
            appendix_started = True
        for b in blocks:
            if b["type"] == "heading":
                if number_headings and not b["unnumbered"] and b["level"] <= 3:
                    lvl = b["level"] - 1
                    counters[lvl] += 1
                    for j in range(lvl + 1, 6):
                        counters[j] = 0
                    nums = [str(c) for c in counters[: lvl + 1]]
                    if is_app:
                        nums[0] = chr(ord("A") + counters[0] - 1)
                    b["number"] = ".".join(nums)
                if b["label"]:
                    num = b.get("number")
                    word = "Appendix" if is_app and b["level"] == 1 else "Section"
                    ctx.labels[b["label"]] = f"{word} {num}" if num else f"“{b['text']}”"
            elif b["type"] == "image":
                fig += 1
                b["number"] = fig
                if b["label"]:
                    ctx.labels[b["label"]] = f"Figure {fig}"
            elif b["type"] == "table" and b["caption"] is not None:
                tbl += 1
                b["number"] = tbl
                if b["label"]:
                    ctx.labels[b["label"]] = f"Table {tbl}"
            elif b["type"] == "math" and b["label"]:
                eq += 1
                b["number"] = eq
                ctx.labels[b["label"]] = f"Eq. ({eq})"
            label = b.get("label")
            if label and list(ctx.labels).count(label) > 1:
                ctx.warnings.append(f"{fname}:{b['line']}: duplicate label {label}")


# --------------------------------------------------------------------------------------------
# LaTeX -> Unicode text runs (for $...$ and $$...$$)
# --------------------------------------------------------------------------------------------
_TEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ",
    "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "sum": "Σ", "prod": "Π", "int": "∫", "in": "∈", "notin": "∉", "subset": "⊂",
    "subseteq": "⊆", "cup": "∪", "cap": "∩", "times": "×", "cdot": "·", "cdots": "⋯",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠", "approx": "≈",
    "sim": "~", "propto": "∝", "equiv": "≡", "infty": "∞", "to": "→", "rightarrow": "→",
    "leftarrow": "←", "Rightarrow": "⇒", "mapsto": "↦", "gets": "←", "pm": "±", "mp": "∓",
    "nabla": "∇", "partial": "∂", "forall": "∀", "exists": "∃", "dots": "…", "ldots": "…",
    "max": "max", "min": "min", "arg": "arg", "argmax": "argmax", "argmin": "argmin",
    "log": "log", "exp": "exp", "clip": "clip", "mid": "|", "vert": "|", "lVert": "‖",
    "rVert": "‖", "|": "‖", "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋",
    "lceil": "⌈", "rceil": "⌉", "{": "", "}": "", "%": "%", "_": "_", "#": "#",
    ",": " ", ";": " ", ":": " ", "!": "", "quad": "  ", "qquad": "    ", " ": " ",
}
_CAL = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵"))
_BB = {"E": "𝔼", "R": "ℝ", "N": "ℕ", "P": "ℙ", "Z": "ℤ", "Q": "ℚ", "1": "𝟙"}


def tex_to_runs(tex: str) -> list[tuple[str, str | None]]:
    """Approximate LaTeX math as Unicode text with sub/superscript runs."""
    s = tex
    for _ in range(3):  # unwrap nested text-like commands
        s = re.sub(r"\\(?:text|mathrm|operatorname\*?|texttt|mathbf|mathit|textbf|textit|mbox|boldsymbol)\s*\{([^{}]*)\}",
                   r"\1", s)
    s = re.sub(r"\\mathcal\s*\{([A-Z])\}", lambda m: _CAL[m.group(1)], s)
    s = re.sub(r"\\mathbb\s*\{(\w)\}", lambda m: _BB.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\(hat|bar|tilde)\s*\{?(\w)\}?",
               lambda m: m.group(2) + {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303"}[m.group(1)], s)
    for _ in range(3):
        s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}",
                   lambda m: (m.group(1) if len(m.group(1)) <= 1 else f"({m.group(1)})") + "/"
                   + (m.group(2) if len(m.group(2)) <= 1 else f"({m.group(2)})"), s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", s)
    s = re.sub(r"\\(left|right|big|Big|bigg|Bigg)[lr]?(?![A-Za-z])", "", s)
    s = re.sub(r"\\([A-Za-z]+|.)", lambda m: _TEX_SYMBOLS.get(m.group(1), m.group(1)), s)
    runs: list[tuple[str, str | None]] = []
    buf, i = "", 0
    while i < len(s):
        c = s[i]
        if c in "_^":
            if buf:
                runs.append((buf, None))
                buf = ""
            kind = "sub" if c == "_" else "sup"
            i += 1
            if i < len(s) and s[i] == "{":
                depth, j = 1, i + 1
                while j < len(s) and depth:
                    depth += {"{": 1, "}": -1}.get(s[j], 0)
                    j += 1
                grp = s[i + 1: j - 1]
                i = j
            else:
                grp = s[i] if i < len(s) else ""
                i += 1
            runs.append((grp.replace("{", "").replace("}", ""), kind))
            continue
        if c not in "{}":     # bare braces are LaTeX grouping; \{ \} were mapped to placeholders
            buf += c
        i += 1
    if buf:
        runs.append((buf, None))
    return [(t.replace("", "{").replace("", "}"), k) for t, k in runs if t]


# --------------------------------------------------------------------------------------------
# docx helpers
# --------------------------------------------------------------------------------------------
def _set_run_font(run, name: str | None = None, size: float | None = None) -> None:
    if name:
        run.font.name = name
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), name)
    if size:
        run.font.size = Pt(size)


def _set_style_font(style, name: str, size: float, bold: bool | None = None,
                    color: RGBColor | None = RGBColor(0, 0, 0)) -> None:
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)
    color_el = rpr.find(qn("w:color"))
    if color_el is not None:
        for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
            if color_el.get(qn(attr)) is not None:
                del color_el.attrib[qn(attr)]


def _add_field(paragraph, instr: str, cached: str, run_fmt=None):
    """Insert a complex field (PAGE, SEQ, TOC) with a cached result Word shows before updating."""
    def mk_run():
        r = paragraph.add_run()
        if run_fmt:
            run_fmt(r)
        return r
    r1 = mk_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    r1._element.append(fc)
    r2 = mk_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r2._element.append(it)
    r3 = mk_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "separate")
    r3._element.append(fc)
    r4 = mk_run()
    r4.text = cached
    r5 = mk_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "end")
    r5._element.append(fc)
    return r4


_bookmark_id = [100]


def _add_bookmark(paragraph, name: str) -> None:
    _bookmark_id[0] += 1
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(_bookmark_id[0]))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(_bookmark_id[0]))
    p = paragraph._p
    ppr = p.find(qn("w:pPr"))
    if ppr is not None:
        ppr.addnext(start)
    else:
        p.insert(0, start)
    p.append(end)


def _add_hyperlink(paragraph, url: str, text: str, ctx: Ctx, base: dict) -> None:
    rid = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                                   is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rid)
    paragraph._p.append(link)
    # build runs normally, then move them into the hyperlink element
    before = len(paragraph._p.findall(qn("w:r")))
    add_inline(paragraph, text, ctx, dict(base, link=True))
    runs = paragraph._p.findall(qn("w:r"))[before:]
    for r in runs:
        link.append(r)


def _shade(element, fill: str) -> None:
    ppr = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


# --------------------------------------------------------------------------------------------
# Inline Markdown -> runs
# --------------------------------------------------------------------------------------------
_INLINE_RE = re.compile(
    r"(?P<esc>\\[\\`*_{}\[\]()#+\-.!|$<>~])"
    r"|(?P<code>`+)(?P<codetext>.+?)(?P=code)"
    r"|(?P<tbd>\[\[TBD[^\]]*\]\])"
    r"|(?P<cite>\[(?P<citebody>-?@[\w:-]+[^\]]*)\])"
    r"|(?P<img>!\[[^\]]*\]\([^)]*\))"
    r"|(?P<link>\[(?P<linktext>[^\]]+)\]\((?P<url>[^)\s]+)(?:\s+\"[^\"]*\")?\))"
    r"|(?P<xref>(?<![\w@])@(?P<xkey>(?:fig|tbl|sec|eq):[\w-]+))"
    r"|(?P<ncite>(?<![\w@.])@(?P<nkey>[A-Za-z][\w-]*\d{4}[a-z]?)\b)"
    r"|(?P<bold>\*\*(?P<btext>.+?)\*\*|(?<!\w)__(?P<btext2>.+?)__(?!\w))"
    r"|(?P<ital>(?<![\*\w])\*(?![\s*])(?P<itext>.+?)(?<![\s*])\*(?!\*)|(?<![\w\\])_(?![\s_])(?P<itext2>.+?)(?<![\s_])_(?!\w))"
    r"|(?P<strike>~~(?P<stext>.+?)~~)"
    r"|(?P<math>(?<![\\$\w])\$(?![\s$])(?P<mtext>[^$]+?)(?<![\s\\])\$(?!\w)|\\\((?P<mtext2>.+?)\\\))"
)


def _emit(paragraph, text: str, ctx: Ctx, fmt: dict):
    if not text:
        return None
    run = paragraph.add_run(text)
    style = ctx.style
    if fmt.get("bold"):
        run.bold = True
    if fmt.get("italic"):
        run.italic = True
    if fmt.get("strike"):
        run.font.strike = True
    if fmt.get("code"):
        _set_run_font(run, style["code_font"], (fmt.get("size") or style["size"]) - 1)
    elif fmt.get("math"):
        _set_run_font(run, style["math_font"], fmt.get("size"))
    elif fmt.get("size"):
        _set_run_font(run, None, fmt["size"])
    if fmt.get("vert") == "sub":
        run.font.subscript = True
    elif fmt.get("vert") == "sup":
        run.font.superscript = True
    if fmt.get("link"):
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x99)
        run.font.underline = True
    if fmt.get("tbd"):
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        run.bold = True
    ctx.count_words(text)
    return run


def _cite_text(body: str, ctx: Ctx) -> tuple[str, bool]:
    """'@a; @b, p. 3' -> 'Mnih et al., 2015; Sutton and Barto, 2018, p. 3'. Returns (text, ok)."""
    out, ok = [], True
    for item in body.split(";"):
        item = item.strip()
        m = re.match(r"^(-?)@([\w:-]+)\s*,?\s*(.*)$", item)
        if not m:
            out.append(item)
            continue
        suppress, key, loc = m.groups()
        ref = ctx.refs.get(key)
        if ref is None:
            ok = False
            ctx.warn(f"unknown citation key @{key}")
            out.append(f"[[TBD: unknown citation @{key}]]")
            continue
        ctx.cited.add(key)
        authors = ref.authors.replace(" and ", " & ")
        txt = ref.year if suppress else f"{authors}, {ref.year}"
        out.append(txt + (f", {loc}" if loc else ""))
    return "; ".join(out), ok


def add_inline(paragraph, text: str, ctx: Ctx, fmt: dict | None = None) -> None:
    """Render inline Markdown into runs of `paragraph` (recursive for bold/italic)."""
    fmt = dict(fmt or {})
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() < pos:
            continue
        _emit(paragraph, text[pos: m.start()], ctx, fmt)
        pos = m.end()
        if m.group("esc"):
            _emit(paragraph, m.group("esc")[1], ctx, fmt)
        elif m.group("code"):
            _emit(paragraph, m.group("codetext").strip() if m.group("codetext").startswith(" ") else m.group("codetext"),
                  ctx, dict(fmt, code=True))
        elif m.group("tbd"):
            ctx.tbds.append((ctx.file, ctx.line, m.group("tbd")))
            _emit(paragraph, m.group("tbd"), ctx, dict(fmt, tbd=True))
        elif m.group("cite"):
            txt, _ = _cite_text(m.group("citebody"), ctx)
            _emit(paragraph, "(", ctx, fmt)
            add_inline(paragraph, txt, ctx, fmt)
            _emit(paragraph, ")", ctx, fmt)
        elif m.group("img"):
            ctx.warn("inline image ignored (put images in their own paragraph)")
        elif m.group("link"):
            url, label = m.group("url"), m.group("linktext")
            if re.match(r"^(https?|mailto):", url):
                _add_hyperlink(paragraph, url, label, ctx, fmt)
            else:
                add_inline(paragraph, label, ctx, fmt)   # repo-relative link: text only
        elif m.group("xref"):
            key = m.group("xkey")
            if key in ctx.labels:
                _emit(paragraph, ctx.labels[key], ctx, fmt)
            else:
                ctx.warn(f"unknown cross-reference @{key}")
                tb = f"[[TBD: unknown ref @{key}]]"
                ctx.tbds.append((ctx.file, ctx.line, tb))
                _emit(paragraph, tb, ctx, dict(fmt, tbd=True))
        elif m.group("ncite"):
            key = m.group("nkey")
            ref = ctx.refs.get(key)
            if ref is None:
                _emit(paragraph, m.group("ncite"), ctx, fmt)   # not a citation (e.g. an e-mail-ish token)
            else:
                ctx.cited.add(key)
                _emit(paragraph, f"{ref.authors} ({ref.year})", ctx, fmt)
        elif m.group("bold"):
            add_inline(paragraph, m.group("btext") or m.group("btext2"), ctx, dict(fmt, bold=True))
        elif m.group("ital"):
            add_inline(paragraph, m.group("itext") or m.group("itext2"), ctx, dict(fmt, italic=True))
        elif m.group("strike"):
            add_inline(paragraph, m.group("stext"), ctx, dict(fmt, strike=True))
        elif m.group("math"):
            for t, vert in tex_to_runs(m.group("mtext") or m.group("mtext2")):
                _emit(paragraph, t, ctx, dict(fmt, math=True, vert=vert))
        else:  # pragma: no cover
            _emit(paragraph, m.group(0), ctx, fmt)
    _emit(paragraph, text[pos:], ctx, fmt)


# --------------------------------------------------------------------------------------------
# Block rendering
# --------------------------------------------------------------------------------------------
def _new_num_id(doc, style_name: str) -> tuple[int | None, int]:
    """A fresh numbering instance for an ordered list style, so each list restarts at 1."""
    try:
        style = doc.styles[style_name]
        numpr = style.element.pPr.numPr
        num_id = numpr.numId.val
        ilvl = numpr.ilvl.val if numpr.ilvl is not None else 0
        numbering = doc.part.numbering_part.numbering_definitions._numbering
        abstract_id = numbering.num_having_numId(num_id).abstractNumId.val
        num = numbering.add_num(abstract_id)
        num.add_lvlOverride(ilvl=ilvl).add_startOverride(1)
        return num.numId, ilvl
    except Exception:   # template without numbering: Word continues the default list
        return None, 0


def _fit_columns(table, rows, ncols, pt, total=6.5):
    """Column widths (inches) from the text: every column fits its longest word, the rest goes to the long ones."""
    def clean(s):
        return re.sub(r"[*`$]|\\(?=[a-z])", "", s)
    cells = [[clean(r[c]) if c < len(r) else "" for r in rows] for c in range(ncols)]
    inch = pt / 72 * 0.56                 # average Arial character, a little generous
    need = [max(len(w) for s in col for w in (s.split() or [""])) * inch + 0.2 for col in cells]
    want = [max(n, max(len(s) for s in col) * inch + 0.2) for n, col in zip(need, cells)]
    if sum(want) <= total:
        widths = want
    else:
        spare, extra = max(total - sum(need), 0), [w - n for w, n in zip(want, need)]
        widths = [n + spare * e / (sum(extra) or 1) for n, e in zip(need, extra)]
        widths = [w * total / sum(widths) for w in widths]
    table.autofit = False
    for c, w in enumerate(widths):
        table.columns[c].width = Inches(w)
        for cell in table.columns[c].cells:
            cell.width = Inches(w)


def _caption(doc, kind: str, number: int, text: str, ctx: Ctx, above: bool):
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if kind == "Figure" else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.keep_with_next = above

    def bold(r):
        r.bold = True
    r = p.add_run(f"{kind} ")
    r.bold = True
    _add_field(p, f"SEQ {kind} \\* ARABIC", str(number), bold)
    r = p.add_run(". ")
    r.bold = True
    add_inline(p, text, ctx)
    return p


def _resolve_image(b: dict, src_root: Path) -> Path | None:
    rel = b["path"]
    for base in (b["src_dir"], src_root, REPO_ROOT):
        p = (base / rel).resolve()
        if p.exists():
            return p
    return None


def render_blocks(doc, blocks: list[dict], ctx: Ctx, src_root: Path, fname: str) -> None:
    st = ctx.style
    ctx.file = fname
    for b in blocks:
        ctx.line = b["line"]
        t = b["type"]
        if t == "heading":
            level = min(b["level"], 4)
            p = doc.add_heading(level=level)
            num = b.get("number")
            if num:
                p.add_run(f"{num}  " if level == 1 else f"{num} ")
            add_inline(p, b["text"], ctx)
            if b.get("label"):
                _add_bookmark(p, re.sub(r"\W", "_", b["label"])[:40])
            if ctx.in_body and ctx.need_body_mark:
                _add_bookmark(p, "body_start")
                ctx.need_body_mark = False
        elif t == "para":
            p = doc.add_paragraph()
            add_inline(p, b["text"], ctx)
        elif t == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.4)
            p.paragraph_format.right_indent = Inches(0.4)
            add_inline(p, b["text"], ctx, {"italic": True})
        elif t == "list":
            num_ids: dict[int, tuple] = {}
            for it in b["items"]:
                ctx.line = it["line"]
                lvl = it["level"]
                base = "List Number" if it["ordered"] else "List Bullet"
                sname = base if lvl == 0 else f"{base} {lvl + 1}"
                p = doc.add_paragraph(style=sname)
                p.paragraph_format.space_after = Pt(2)
                if it["ordered"]:
                    if lvl not in num_ids:
                        num_ids[lvl] = _new_num_id(doc, sname)
                    nid, ilvl = num_ids[lvl]
                    if nid is not None:
                        numpr = p._p.get_or_add_pPr().get_or_add_numPr()
                        numpr.get_or_add_ilvl().val = ilvl
                        numpr.get_or_add_numId().val = nid
                for deeper in [k for k in num_ids if k > lvl]:
                    del num_ids[deeper]   # a nested ordered list restarts after its parent item
                add_inline(p, it["text"], ctx)
            # small gap after the list
            p.paragraph_format.space_after = Pt(8)
        elif t == "code":
            for k, ln in enumerate(b["lines"] or [""]):
                p = doc.add_paragraph(style="Code Block")
                if k == len(b["lines"]) - 1:
                    p.paragraph_format.space_after = Pt(8)
                p.add_run(ln.replace("\t", "    ") or " ")
                ctx.count_words(ln)
                if ctx.in_body:
                    ctx.code_lines_body += 1
                tbd = TBD_RE.search(ln)
                if tbd:   # listed, but not highlighted inside code
                    ctx.tbds.append((fname, b["line"] + k + 1, tbd.group(0)))
        elif t == "math":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for txt, vert in tex_to_runs(b["tex"]):
                _emit(p, txt, ctx, {"math": True, "vert": vert})
            if b.get("number"):
                p.add_run(f"\t({b['number']})")
        elif t == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif t == "image":
            path = _resolve_image(b, src_root)
            width = st["figure_width_in"]
            w_opt = b["opts"].get("width")
            if w_opt:
                if w_opt.endswith("%"):
                    width = 6.5 * float(w_opt[:-1]) / 100
                elif w_opt.endswith("in"):
                    width = float(w_opt[:-2])
                elif w_opt.endswith("cm"):
                    width = float(w_opt[:-2]) / 2.54
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.0
            if path is None or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff"):
                why = "missing" if path is None else f"unsupported format {path.suffix}"
                ctx.warn(f"figure {b['path']} {why}: placeholder inserted")
                tb = f"[[TBD: figure {b['path']} ({why})]]"
                ctx.tbds.append((fname, b["line"], tb))
                _emit(p, tb, ctx, {"tbd": True})
            else:
                try:
                    from PIL import Image  # optional: keep tall figures on the page
                    with Image.open(path) as im:
                        w_px, h_px = im.size
                    if h_px / w_px * width > st["figure_max_height_in"]:
                        width = st["figure_max_height_in"] * w_px / h_px
                except Exception:
                    pass
                p.add_run().add_picture(str(path), width=Inches(width))
                if path.stat().st_size > 1_000_000:
                    ctx.warn(f"figure {b['path']} is {path.stat().st_size / 1e6:.1f} MB (stage-5 rule: < 1 MB)")
            if ctx.in_body:
                ctx.n_figures_body += 1
            _caption(doc, "Figure", b["number"], b["caption"], ctx, above=False)
        elif t == "table":
            if b["caption"] is not None:
                _caption(doc, "Table", b["number"], b["caption"], ctx, above=True)
            ncols = max([len(b["header"])] + [len(r) for r in b["rows"]])
            table = doc.add_table(rows=1 + len(b["rows"]), cols=ncols)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            align_map = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                         "right": WD_ALIGN_PARAGRAPH.RIGHT}
            for ri, row in enumerate([b["header"]] + b["rows"]):
                for ci in range(ncols):
                    cell = table.cell(ri, ci)
                    p = cell.paragraphs[0]
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(0)
                    p.alignment = align_map[b["aligns"][ci] if ci < len(b["aligns"]) else "left"]
                    txt = row[ci] if ci < len(row) else ""
                    add_inline(p, txt, ctx, {"size": st["table_size"], "bold": ri == 0})
                if ri == 0:   # repeat the header row on every page
                    trpr = table.rows[0]._tr.get_or_add_trPr()
                    hdr = OxmlElement("w:tblHeader")
                    hdr.set(qn("w:val"), "true")
                    trpr.append(hdr)
                    for ci in range(ncols):
                        tcpr = table.cell(0, ci)._tc.get_or_add_tcPr()
                        shd = OxmlElement("w:shd")
                        shd.set(qn("w:val"), "clear")
                        shd.set(qn("w:color"), "auto")
                        shd.set(qn("w:fill"), "E7E6E6")
                        tcpr.append(shd)
            _fit_columns(table, [b["header"]] + b["rows"], ncols, st["table_size"])
            if ctx.in_body:
                ctx.table_rows_body += 1 + len(b["rows"])
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        else:  # pragma: no cover
            ctx.warn(f"unknown block type {t}")


# --------------------------------------------------------------------------------------------
# Document setup, title page, references
# --------------------------------------------------------------------------------------------
def setup_document(st: dict):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)   # US Letter; A4 via meta.style.paper
    if st.get("paper", "letter").lower() == "a4":
        sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    m = Inches(st["margins_in"])
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = m
    sec.different_first_page_header_footer = True   # no page number on the title page

    normal = doc.styles["Normal"]
    _set_style_font(normal, st["font"], st["size"], color=None)
    pf = normal.paragraph_format
    pf.line_spacing = st["line_spacing"]
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)

    for lvl, size in enumerate(st["heading_sizes"], 1):
        hs = doc.styles[f"Heading {lvl}"]
        _set_style_font(hs, st["font"], size, bold=True)
        hs.font.italic = False
        hs.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
        hs.paragraph_format.space_after = Pt(6)
        hs.paragraph_format.keep_with_next = True
        hs.paragraph_format.line_spacing = 1.15
    for name in ("Title", "Subtitle"):
        _set_style_font(doc.styles[name], st["font"], 22 if name == "Title" else 14,
                        bold=name == "Title")
    cap = doc.styles["Caption"]
    _set_style_font(cap, st["font"], st["caption_size"], bold=False)
    cap.font.italic = False
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.15
    for name in ("List Bullet", "List Bullet 2", "List Bullet 3", "List Number", "List Number 2",
                 "List Number 3"):
        _set_style_font(doc.styles[name], st["font"], st["size"], color=None)

    code = doc.styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = normal
    _set_style_font(code, st["code_font"], st["code_size"], color=None)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.space_after = Pt(0)
    code.paragraph_format.left_indent = Inches(0.2)
    _shade(code.element.get_or_add_pPr(), "F2F2F2")
    ref = doc.styles.add_style("Reference Entry", WD_STYLE_TYPE.PARAGRAPH)
    ref.base_style = normal
    ref.paragraph_format.left_indent = Inches(0.5)
    ref.paragraph_format.first_line_indent = Inches(-0.5)
    ref.paragraph_format.space_after = Pt(6)

    # page number, centred in the footer of every page except the title page
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_field(fp, "PAGE", "1")
    return doc


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def resolve_meta(meta: dict) -> dict:
    meta = dict(meta)
    if str(meta.get("date", "auto")).lower() == "auto":
        d = _dt.date.today()
        meta["date"] = f"{d.day} {d.strftime('%B %Y')}"
    if str(meta.get("commit", "auto")).lower() == "auto":
        h = _git("rev-parse", "--short=10", "HEAD")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
        if h is None:
            meta["commit"] = "[[TBD: commit hash]]"
        else:
            meta["commit"] = h + (" (uncommitted changes: rebuild from a clean commit before submitting)"
                                  if dirty else "")
    return meta


def title_page(doc, meta: dict, ctx: Ctx) -> None:
    ctx.file, ctx.line = "meta.yaml", 0
    ctx.in_body = False

    def centred(text, size=None, bold=False, space_after=6, style=None):
        p = doc.add_paragraph(style=style)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space_after)
        add_inline(p, str(text), ctx, {"size": size, "bold": bold})
        return p

    for _ in range(3):
        doc.add_paragraph()
    if meta.get("draft"):
        centred("[[TBD: DRAFT - not the submitted version]]", size=11, space_after=18)
    centred(meta.get("title", "[[TBD: title]]"), size=22, bold=True, space_after=12)
    if meta.get("subtitle"):
        centred(meta["subtitle"], size=14, space_after=36)
    course = meta.get("course", "")
    if meta.get("course_number"):
        course = f"{course} ({meta['course_number']})"
    for line in (course, meta.get("institution"), meta.get("semester")):
        if line:
            centred(line, space_after=2)
    if meta.get("lecturer"):
        centred(f"Lecturer: {meta['lecturer']}", space_after=24)

    team = meta.get("team") or []
    if team:
        centred("Team", bold=True, space_after=4)
        tbl = doc.add_table(rows=len(team), cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, member in enumerate(team):
            if isinstance(member, str):
                member = {"name": member}
            for j, val in enumerate((member.get("name", ""), member.get("student_id", ""))):
                cp = tbl.cell(i, j).paragraphs[0]
                cp.paragraph_format.space_after = Pt(0)
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(cp, str(val), ctx)
    doc.add_paragraph()
    if meta.get("date"):
        centred(meta["date"], space_after=18)
    if meta.get("repo_url"):
        centred(f"Code: {meta['repo_url']}", size=10, space_after=0)
    if meta.get("commit"):
        centred(f"Commit: `{meta['commit']}`", size=10, space_after=0)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    if meta.get("toc"):
        doc.add_heading("Contents", level=1)
        p = doc.add_paragraph()
        _add_field(p, 'TOC \\o "1-3" \\h \\z \\u',
                   "Table of contents: in Word, right-click here and choose Update Field.")
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    ctx.in_body = True


def references_section(doc, refs: list[Reference], ctx: Ctx, heading: str) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    h = doc.add_heading(heading, level=1)
    _add_bookmark(h, "refs_start")
    ctx.in_body = False
    ctx.file = "references.md"
    if not refs:
        p = doc.add_paragraph()
        tb = "[[TBD: references.md is missing or empty]]"
        ctx.tbds.append(("references.md", 0, tb))
        _emit(p, tb, ctx, {"tbd": True})
        return
    for r in refs:
        p = doc.add_paragraph(style="Reference Entry")
        add_inline(p, r.text, ctx)


# --------------------------------------------------------------------------------------------
# Page count: Word (COM) -> LibreOffice -> estimate
# --------------------------------------------------------------------------------------------
_WORD_PS = r"""
$ErrorActionPreference = 'Stop'
$w = $null; $d = $null
# Word may hand back an instance that was already running (the user's): then close only our
# document and never quit it. Only a WINWORD process that appeared for this call is ours.
$before = @(Get-Process WINWORD -ErrorAction SilentlyContinue | ForEach-Object Id)
try {
  $w = New-Object -ComObject Word.Application
  $mine = @(Get-Process WINWORD -ErrorAction SilentlyContinue | ForEach-Object Id | Where-Object { $before -notcontains $_ })
  $w.Visible = $false
  $w.DisplayAlerts = 0
  $d = $w.Documents.Open($env:RB_DOCX, $false, $true, $false)
  [void]$d.Fields.Update()
  $d.Repaginate()
  $total = $d.ComputeStatistics(2)
  $body = -1; $refs = -1
  if ($d.Bookmarks.Exists('body_start')) { $body = $d.Bookmarks.Item('body_start').Range.Information(3) }
  if ($d.Bookmarks.Exists('refs_start')) { $refs = $d.Bookmarks.Item('refs_start').Range.Information(3) }
  if ($env:RB_PDF) { $d.ExportAsFixedFormat($env:RB_PDF, 17) }
  Write-Output "RB_RESULT $total $body $refs"
} finally {
  if ($d) { try { $d.Close(0) } catch {} }
  if ($w -and $mine.Count -gt 0) {
    try { $w.NormalTemplate.Saved = $true } catch {}   # no hidden "save Normal.dotm?" prompt
    try { $w.Quit(0) } catch {}
  }
  if ($w) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($w) }
  [GC]::Collect(); [GC]::WaitForPendingFinalizers()
  foreach ($id in $mine) {   # our own hidden instance only
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and -not $p.WaitForExit(10000)) { Stop-Process -Id $id -Force; Write-Output "RB_KILLED $id" }
  }
}
"""


def word_page_count(docx: Path, pdf: Path | None) -> dict | None:
    if os.name != "nt" or not shutil.which("powershell"):
        return None
    env = dict(os.environ, RB_DOCX=str(docx.resolve()), RB_PDF=str(pdf.resolve()) if pdf else "")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _WORD_PS],
                           capture_output=True, text=True, timeout=300, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    if "RB_KILLED" in r.stdout:
        print("note: the hidden Word instance did not quit by itself and was stopped", file=sys.stderr)
    m = re.search(r"RB_RESULT (-?\d+) (-?\d+) (-?\d+)", r.stdout)
    if not m:
        if r.stderr.strip():
            print(f"note: Word page count failed: {r.stderr.strip().splitlines()[-1]}", file=sys.stderr)
        return None
    total, body, refs = (int(x) for x in m.groups())
    return {"method": "Microsoft Word (COM)", "total": total, "body_start_page": body,
            "refs_start_page": refs}


def soffice_page_count(docx: Path, pdf: Path | None) -> dict | None:
    exe = shutil.which("soffice") or shutil.which("soffice.exe")
    for cand in (r"C:\Program Files\LibreOffice\program\soffice.exe",
                 r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
                 "/usr/bin/soffice", "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if not exe and Path(cand).exists():
            exe = cand
    if not exe:
        return None
    with tempfile.TemporaryDirectory() as td:
        try:
            subprocess.run([exe, "--headless", "--convert-to", "pdf", "--outdir", td, str(docx)],
                           capture_output=True, timeout=300)
        except (OSError, subprocess.SubprocessError):
            return None
        out = Path(td) / (docx.stem + ".pdf")
        if not out.exists():
            return None
        data = out.read_bytes()
        n = len(re.findall(rb"/Type\s*/Page(?!s)", data))
        if pdf:
            shutil.copyfile(out, pdf)
    return {"method": "LibreOffice PDF export", "total": n, "body_start_page": -1, "refs_start_page": -1}


def estimate_pages(ctx: Ctx, has_toc: bool) -> dict:
    """Arial 12 / 1.5 spacing: ~375 words per page (final-report-outline.md rule of thumb)."""
    body = (ctx.words_body / 375 + ctx.n_figures_body * 0.42 + ctx.table_rows_body * 0.045
            + ctx.code_lines_body * 0.025)
    after = ctx.words_after / 375
    return {"method": "estimate (words/375 + 0.42 per figure + 0.045 per table row)",
            "body_pages": round(body, 1), "front_pages": 1 + (1 if has_toc else 0),
            "refs_and_appendix_pages": round(after + 0.5, 1)}


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="folder with meta.yaml, sections/, references.md (default: public/reports/final)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output .docx (default: <src>/build/report-draft.docx)")
    ap.add_argument("--pdf", action="store_true", help="also write <out>.pdf (needs Word or LibreOffice)")
    ap.add_argument("--no-pagecount", action="store_true", help="skip Word/LibreOffice, print the estimate only")
    ap.add_argument("--fail-on-tbd", action="store_true",
                    help="exit 1 if any [[TBD ...]] marker or unknown citation remains (for the final build)")
    args = ap.parse_args(argv)

    src: Path = args.src.resolve()
    out: Path = (args.out or (src / "build" / "report-draft.docx")).resolve()
    meta_path = src / "meta.yaml"
    if not meta_path.exists():
        print(f"error: {meta_path} not found", file=sys.stderr)
        return 2
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    st = dict(DEFAULT_STYLE, **(meta.get("style") or {}))
    meta = resolve_meta(meta)

    refs_list, ref_warnings = parse_references(src / meta.get("references", "references.md"))
    ctx = Ctx(style=st, refs={r.key: r for r in refs_list})
    ctx.warnings.extend(ref_warnings)

    sec_dir = src / "sections"
    files = sorted(p for p in sec_dir.glob("*.md") if not p.name.startswith("_")) if sec_dir.exists() else []
    if not files:
        ctx.warnings.append(f"no section files in {sec_dir}")
    app_from = str(meta.get("appendix_from", "90"))
    parts = [(p.name, parse_blocks(p.read_text(encoding="utf-8"), p), p.name >= app_from) for p in files]
    number_blocks(parts, bool(meta.get("number_headings", True)), ctx)

    doc = setup_document(st)
    title_page(doc, meta, ctx)
    ctx.need_body_mark = True
    refs_done = False
    for fname, blocks, is_app in parts:
        if is_app and not refs_done:
            references_section(doc, refs_list, ctx, meta.get("references_heading", "References"))
            refs_done = True
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            ctx.in_body = False
        render_blocks(doc, blocks, ctx, src, fname)
    if not refs_done:
        references_section(doc, refs_list, ctx, meta.get("references_heading", "References"))

    unused = [r.key for r in refs_list if not r.key.startswith("_ref") and r.key not in ctx.cited]
    if unused:
        ctx.warnings.append(f"references never cited: {', '.join(unused)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(out)
    except PermissionError:
        print(f"error: cannot write {out} (is it open in Word?)", file=sys.stderr)
        return 2

    pdf = out.with_suffix(".pdf") if args.pdf else None
    est = estimate_pages(ctx, bool(meta.get("toc")))
    exact = None
    if not args.no_pagecount:
        exact = word_page_count(out, pdf) or soffice_page_count(out, pdf)

    print(f"wrote {out}")
    if pdf and pdf.exists():
        print(f"wrote {pdf}")
    print(f"sections: {len(files)} files ({', '.join(f for f, _, _ in parts) or '-'})")
    print(f"figures: {sum(1 for _, bl, _ in parts for b in bl if b['type'] == 'image')}, "
          f"tables: {sum(1 for _, bl, _ in parts for b in bl if b['type'] == 'table')}, "
          f"references: {len(refs_list)} ({len(ctx.cited)} cited), words in body: {ctx.words_body}")
    pages: dict = {"estimate": est}
    if exact:
        pages["exact"] = exact
        line = f"pages ({exact['method']}): {exact['total']} total"
        if exact["refs_start_page"] > 0:
            body_first = exact["body_start_page"] if exact["body_start_page"] > 0 else 2
            body_pages = exact["refs_start_page"] - body_first
            exact["body_pages"] = body_pages
            exact["title_and_front_pages"] = body_first - 1
            exact["refs_and_appendix_pages"] = exact["total"] - exact["refs_start_page"] + 1
            line += (f"; body {body_pages} (pages {body_first}-{exact['refs_start_page'] - 1}), "
                     f"title/front {body_first - 1}, references+appendix {exact['refs_and_appendix_pages']}")
            verdict = "OK" if 8 <= body_pages <= 20 else ("TOO SHORT" if body_pages < 8 else "TOO LONG")
            line += f"  -> guideline 8-20 pages excl. references: {verdict}"
        print(line)
        print(f"  (word-count estimate for comparison: body ~{est['body_pages']} pages)")
    else:
        print(f"pages (ESTIMATE, no Word/LibreOffice): body ~{est['body_pages']}, front {est['front_pages']}, "
              f"references+appendix ~{est['refs_and_appendix_pages']}  (guideline: 8-20 excl. references)")

    if ctx.tbds:
        print(f"\n[[TBD]] markers: {len(ctx.tbds)} (highlighted yellow in the docx)")
        for f, ln, txt in ctx.tbds:
            print(f"  {f}:{ln}: {txt}")
    if ctx.warnings:
        print(f"\nwarnings: {len(ctx.warnings)}")
        for w in ctx.warnings:
            print(f"  {w}")

    summary = {"output": str(out), "pdf": str(pdf) if pdf and pdf.exists() else None,
               "built": _dt.datetime.now().isoformat(timespec="seconds"), "commit": meta.get("commit"),
               "sections": [f for f, _, _ in parts], "pages": pages, "words_body": ctx.words_body,
               "tbds": [{"file": f, "line": ln, "text": t} for f, ln, t in ctx.tbds],
               "warnings": ctx.warnings, "uncited_references": unused}
    (out.parent / "build-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.fail_on_tbd and (ctx.tbds or any("unknown citation" in w for w in ctx.warnings)):
        print("\n--fail-on-tbd: unresolved markers remain", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
