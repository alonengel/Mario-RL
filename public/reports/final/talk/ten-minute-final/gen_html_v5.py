"""Port of build_pptx5.py (v5, 2026-12-28 notes) — was: port of build_pptx4.py (v4, 2026-12-27 notes) — was: port of build_pptx3.py (v3, 12 buttons) to the web Slides artifact: same 12 slides, same coordinates (1920x1080),
speaker notes copied from the built .pptx so the two decks cannot drift apart."""
import json, os, random, html
from pptx import Presentation

D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, "root", "project")
MY = os.path.join(D, "img")
NOTES = [s.notes_slide.notes_text_frame.text for s in Presentation(os.path.join(D, "mario-rl-talk-v5.pptx")).slides]

INK, PAPER, PAPER2, BODY, ACCENT, ACCENT_HI = "#14213D", "#FBFBF8", "#EEF1F6", "#4A5568", "#C2410C", "#F08A4B"
SOFT, GRAY, SLATE, BLUE, LINE, EMPTY = "#BFCCE0", "#9AA5B8", "#5B6577", "#2563A8", "#D5DBE5", "#E3E8F0"
A = {"s1": "1948ba6f7c33f4227146d6c8069f9ba4", "s2": "2bd2cfc476c91799d84172593dbdfd7d", "s3": "00c7c795957f75cb9813eae86c9ba6ad",
     "s4": "ec672cdb30271af4820c45b73e40fdd9", "frame": "d621358ea70ae955ef7bb30ed1f24739",
     "sky_n": "31c2e9a52f2aa65b241d5599e85ccf92", "sky_b": "3b1dc0256866161c814f26bc8f86052e"}
V = {"random": ("658cab3c894426cf5dc8220a2c6b1bfc", "3bb02628df5b9b47191805b9a420a552"),
     "ppo": ("b94354f64d479af3a2ea6a797690f8a5", "7eb90f2cb0c167ef8be41ad70bc100a5"),
     "ppo12": ("d588c1cc8f8f66ae43417c3fe8370971", "55c5187469dd37bd66a66c71c44a5029"),
     "b12warp": ("8b64406f7ea1766957122638e2d0ab5b", "bdadf9423e9eaf972d4d5655a18849e4")}
GS = "'Space Grotesk',Arial,sans-serif"


class S:
    def __init__(s, sid, bg, cls=""):
        s.id, s.bg, s.cls, s.parts, s.lines = sid, bg, cls, [], []

    def t(s, x, y, w, content, size=24, color=BODY, bold=False, align="left", font=None, extra=""):
        fw = "700" if bold else "400"
        f = f"font-family:{font};" if font else ""
        s.parts.append(f'<p style="position:absolute;left:{x:.0f}px;top:{y:.0f}px;width:{w:.0f}px;margin:0;font-size:{size}px;'
                       f'line-height:1.25;color:{color};font-weight:{fw};text-align:{align};{f}{extra}">{content}</p>')

    def b(s, x, y, w, h, color, radius=0, extra="", inner="", cls=""):
        c = f' class="{cls}"' if cls else ""
        s.parts.append(f'<div{c} style="position:absolute;left:{x:.0f}px;top:{y:.0f}px;width:{max(w,0):.0f}px;height:{h:.0f}px;'
                       f'background:{color};border-radius:{radius}px;box-sizing:border-box;{extra}">{inner}</div>')

    def img(s, x, y, w, h, aid, alt, video=None, radius=12):
        v = f' data-video="/_blob/{video}"' if video else ""
        s.parts.append(f'<img src="/_blob/{aid}"{v} alt="{html.escape(alt)}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;'
                       f'height:{h}px;object-fit:cover;border-radius:{radius}px;image-rendering:pixelated">')

    def arrow(s, x1, y1, x2, y2, color=INK, width=3):
        s.lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" marker-end="url(#ah-{s.id})"/>')

    def header(s, eyebrow, title, dark=False):
        s.t(128, 112, 1664, eyebrow.upper(), 24, ACCENT_HI if dark else ACCENT, True, extra="letter-spacing:.06em")
        s.t(128, 160, 1664, title, 72, PAPER if dark else INK, True, font=GS, extra="line-height:1.08")

    def footer(s, txt, dark=False):
        s.t(128, 990, 1664, txt, 24, SOFT if dark else BODY)

    def html(s, note):
        svg = ""
        if s.lines:
            svg = (f'<svg width="1920" height="1080" style="position:absolute;left:0;top:0;pointer-events:none" aria-hidden="true">'
                   f'<defs><marker id="ah-{s.id}" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">'
                   f'<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>{"".join(s.lines)}</svg>')
        cls = f' class="{s.cls}"' if s.cls else ""
        return (f'<section id="{s.id}"{cls} style="position:relative;padding:0;background:{s.bg}">\n'
                + "\n".join(s.parts) + "\n" + svg + f"\n<aside>{html.escape(note)}</aside>\n</section>\n")



# ---- v3 body: mirrors build_pptx3.py slide by slide (same coordinates, 1920 x 1080) ----
GREEN, PEACH, PEACH2 = "#2F7D4F", "#FFD2B3", "#E8A27C"
A |= {"cover": "94aaea3e42689d540a5d0e7bfa6a85f3"}
# (poster, video), as in V
V |= {"random12": ("d8d76042a266cfc1cd23daca68f1dd60", "85122df877e9a734fe812566cfe08b1b"),
      "b12ppo": ("4c484f18470c439d97034f5c02852d4e", "ae3581509eac2381d1e2533b93f7d9e6"),
      "b12map": ("f76921bb6d2654d718a60d21eb1335ea", "6995671e2584d58a24f6db9b8d05ef12"),
      "human": ("5714c7a8a4e84bc9fb2f36ca38161e8e", "80761b11f22d3be706337cf808cb16e7"),
      "b12map22n": ("d115d7d1c0364adca52ab78871d1c5ef", "729c39149f268fb5862e9b232047c6da"),
      "b12dqn3": ("ededb4917a51e7a80cf4e0091c664595", "34f38df18cebf0054e87e0b2a90d41e6"),
      "b12fixmap": ("342af6185f355cc824a25f48d9418590", "e5abf8f66ed9128396ffa29087d994b8")}
REFS = [(561, "random play", "561", GRAY), (1159, "human", "1,159", BLUE), (1742, "best public researcher", "1,742", GREEN)]
PENDING = "result coming: Alon is running it"

def header(s, eyebrow, title, dark=False):
    s.t(128, 100, 1664, eyebrow.upper(), 24, ACCENT_HI if dark else ACCENT, True, extra="letter-spacing:.06em")
    s.t(128, 142, 1664, title, 68, PAPER if dark else INK, True, font=GS, extra="line-height:1.08")

def footer(s, txt, dark=False):
    s.t(128, 996, 1664, txt, 22, SOFT if dark else BODY)

def label_box(s, x, y, w, h, fill, inner_html, color=PAPER, line=None, radius=18):
    border = f"border:2px solid {line};" if line else ""
    s.b(x, y, w, h, fill, radius, f"{border}display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;padding:0 14px;color:{color};font-weight:700",
        inner_html)

def sub(t, color, size=20):
    return f'<span style="font-size:{size}px;font-weight:400;color:{color};line-height:1.25">{t}</span>'

def big(t, size):
    return f'<span style="font-size:{size}px;line-height:1.15">{t}</span>'

def vline(s, x, y1, y2, color, width=3):
    s.b(x - 1, y1, 0, y2 - y1, "transparent", extra=f"border-left:{width}px dashed {color}")

def side_clip(s, key, caption_html, dark=False):
    poster, video = V[key]
    import re as _re
    s.img(1520, 300, 272, 255, poster, "Example game: " + html.unescape(_re.sub(r"<[^>]+>", "", caption_html.replace("<br>", " · "))), video, radius=10)
    s.t(1520, 566, 272, caption_html, 22, SOFT if dark else BODY)

def bars(s, rows, y0=330, rowh=78, bh=50, bx=700, sc=0.235, x_lab=128, w_lab=548, dark=False, refs=REFS, gap_after=(), flag=False):
    bg = INK if dark else s.bg
    ys, y = [], y0
    for i in range(len(rows)):
        if i in gap_after: y += 22
        ys.append(y); y += rowh
    top, bot = y0 - 64, ys[-1] + bh + 12
    lines = [(v, n + " ", val, c) for v, n, val, c in refs] + ([(3161, "flag ", "3,161", ACCENT_HI)] if flag else [])
    for k, (v, n, val, c) in enumerate(lines):
        xx = bx + v * sc
        vline(s, xx, top + 30, bot, c)
        close = len(lines) > 1 and min(abs(lines[i][0] - lines[i + 1][0]) * sc for i in range(len(lines) - 1)) < 200
        s.t(xx - 130, top - 4 - (36 * k if close else (36 if k == 1 else 0)), 260, f'{n}<b>{val}</b>', 20, SOFT if dark and c != ACCENT_HI else c, align="center", extra="white-space:nowrap")
    for i, ((lab, v, col, sb), y) in enumerate(zip(rows, ys)):
        s.t(x_lab, y + (2 if sb else 9), w_lab, lab, 26, PAPER if dark else INK, True, "right")
        if sb: s.t(x_lab, y + 36, w_lab, sb, 20, SOFT if dark else BODY, align="right")
        if v is None:
            s.b(bx, y, 380, bh, bg, 0, f"border:3px dashed {SLATE}")
            s.t(bx + 16, y + 10, 360, PENDING, 22, SLATE)
        else:
            s.b(bx, y, v * sc, bh, col, 0, "border-radius:0 6px 6px 0", cls=f"rise d{min(i + 1, 4)}")
            lab_v = f"{v:,}"
            s.t(bx + v * sc + 6, y + 5, 19 * len(lab_v) + 14, lab_v, 30, PAPER if dark else INK, True, extra=f"background:{bg};padding:0 6px")
    return ys


# ---- v4 assets (uploaded 2026-12-28): (poster, video) ----
V |= {"i_random12": ("bb6ff5eb17a11bd8330ffaf3aab610be", "3b75d028042cbafb79470efe4b27791e"),
      "i_b12dqn3": ("9f5a52244df5e21a021cd1c9a8089b37", "b0e887e08dd29a5b3920d16f9979fdea"),
      "i_b12ppo": ("aae760c8d2ba28444cf7d7f00f7ad4e7", "34d32d4b85cc26eb2276a148c85ac5e7"),
      "i_b12map": ("7b3c0c9d182a558700b0c9005f3b2b91", "8af2f4106eb3267d88a8b2c1b97fce63"),
      "i_b12cells": ("b66f7f2b60f82c9d12d5c7072458f64b", "4496b8474c652c08c186a88eecda8723"),
      "b12zero": ("e1c433864a83c01a04c7bc3566daeaac", "0d5c71389d78690aa71fdb223135c3b5"),
      "b12rules": ("accbd6e155b15ab2dc16250c96e7c59b", "2d066f774dd18662ce86ca1df9b24111"),
      "b12ppon": ("6178554203bd016bd58ed20ca5aade01", "847a27e7f4699b5683059475abbc301e"),
      "b12ppomap": ("1c4dba1a600ba26426fcec78c84a9782", "f48a96fd0596ed9c69a3296cef5afa34"),
      "b12ppomapn": ("18f060e2c9f69689f1b38ca04eeb2a36", "c2c9f3c5514d2fbd5f0faed0eee6eebe"),
      "b12dqn3skyT": ("4d12689c7ba72348b8ffefc4d820a516", "4791e462f5b9aa7be9ba4a57d0cfce35"),
      "b12mapsky": ("fd7332fdabfe7972f356066f10f319a7", "47f1c4eaa95fa1566b272f9717bb5020"),
      "b12enc": ("718822ac12de0ae83e192250743af790", "333cdffa36d070177664a1f05e516c06")}
PIX = '2<sup style="font-size:.55em">225,792</sup>'
MAPN = '2<sup style="font-size:.55em">1,664</sup>'

def clip(s, key, x, y, w, alt, caption=None, dark=False, h=None, size=22):
    h = h or round(w * 480 / 512)
    poster, video = V[key]
    s.img(x, y, w, h, poster, alt, video, radius=10)
    if caption: s.t(x, y + h + 8, w, caption, size, SOFT if dark else BODY)

def illus(s, key, x, y, w, alt):
    h = round(w * 540 / 960)
    s.b(x - 4, y - 4, w + 8, h + 8, "transparent", 6, f"border:2px solid {LINE}")
    poster, video = V["i_" + key]
    s.img(x, y, w, h, poster, "Full illustration: " + alt, video, radius=4)
    return y + h

def legend(s, y, items, dark=False):
    s.t(128, y, 1300, "    ".join(f'<span style="color:{c}">■</span> {t}' for c, t in items), 22, PAPER if dark else BODY)

V |= {"i_humanpad": ("5a88d5fec465bfaeefc1b287dcf285ad", "14b3da4d33db277a6c5cdf7d8a12e00a"),
      "i_b12fm3": ("e160b5eea9b769f06f34851c96f892e9", "b8be97cc366103ccb91116200af12872"),
      "b12f3": ("0f532d022f76d1f6120a4462850f4193", "c330f60083a63e21c5b1557394aa90d5"),
      "b12gridbase": ("76afe58a128f068929b0ce5fe66a7d07", "3da769154603f6e81ecb10fb75b62a28"),
      "b12ddqn": ("9e9f7efac0b3a2c1138945fc7a0b98c8", "be89491c53ef60e659525f17b1c95c08"),
      "b12opus": ("8b89eb146e613dcbf4fa93e65bcce07a", "6199a62008464d109bb30b451b54a022")}
sup = lambda t: f'<sup style="font-size:.55em">{t}</sup>'
CH = lambda t: f'<b style="color:{ACCENT}">{t}</b>'

def mini_chart(s, rows, x, y, w_lab, w_bar, rowh=34, bh=22, title=None):
    if title: s.t(x, y - 36, w_lab + w_bar + 80, title, 20, ACCENT, True)
    bx, sc = x + w_lab + 12, w_bar / 3161
    bot = y + len(rows) * rowh
    for v, nm, val, col in REFS:
        vline(s, bx + v * sc, y - 4, bot, col, 2)
    for i, (lab, v, col) in enumerate(rows):
        yy = y + i * rowh
        s.t(x, yy + 1, w_lab, lab, 19, INK, True, "right")
        s.b(bx, yy + 3, v * sc, bh, col, 0, "border-radius:0 4px 4px 0")
        s.t(bx + v * sc + 4, yy, 16 * len(f"{v:,}") + 12, f"{v:,}", 20, INK, True, extra=f"background:{s.bg};padding:0 4px")
    s.b(bx, bot + 2, w_bar, 2, SLATE)
    for tv in (0, 1000, 2000, 3000):
        s.b(bx + tv * sc - 1, bot + 2, 2, 8, SLATE)
        s.t(bx + tv * sc - 40, bot + 10, 80, f"{tv:,}", 17, BODY, align="center")
    s.t(bx - 120, bot + 34, w_bar + 260, f'<span style="color:{GRAY}">┆</span> random 561   <span style="color:{BLUE}">┆</span> human 1,159   <span style="color:{GREEN}">┆</span> best researcher 1,742', 17, BODY)

slides = []
# 1 cover
s = S("cover", INK, "dark")
s.img(0, 0, 1920, 1080, A["cover"], "Level 1-1 of Super Mario Bros.: Mario jumps over a Goomba", radius=0)
s.t(128, 150, 1100, "INTRODUCTION TO REINFORCEMENT LEARNING · UNIVERSITY OF HAIFA", 24, ACCENT_HI, True, extra="letter-spacing:.06em")
s.t(128, 210, 1000, f'Mario RL:<br><span style="color:{ACCENT_HI}">Human vs AI</span>', 132, PAPER, True, font=GS, extra="line-height:1.1")
s.t(128, 800, 1000, "Baruh · Michelle · Alon · Ori", 44, PAPER, True)
s.t(128, 870, 1000, "Prof. Teddy Lazebnik · 31.12.26", 32, SOFT)
slides.append(s)

# 2 setting
s = S("setting", PAPER)
header(s, "The setting", "Why Mario is hard for RL")
for i in range(4):
    s.img(128 + i * 20, 290 + i * 20, 150, 150, A[f"s{i+1}"], f"Gray game frame {i+1} of 4", radius=4)
s.t(128, 520, 250, f'<b style="color:{INK}">State s</b><br>the last 4 frames: one frame shows where Mario is, not how fast he moves', 20)
s.arrow(350, 365, 390, 365)
label_box(s, 400, 300, 230, 130, INK, big("CNN", 44) + sub("1.69M weights", SOFT, 22), radius=14)
s.arrow(640, 365, 680, 365)
label_box(s, 690, 300, 300, 130, PAPER2, big("Action a", 34) + sub("1 of 12 button combos", BODY, 22), color=INK, line=LINE, radius=14)
label_box(s, 400, 500, 590, 120, "#FBE9DF", f'<span style="font-size:26px;color:{ACCENT}">Reward r</span>' + sub("+ moving toward the flag  − time used  − 15 if Mario dies", INK, 22), radius=16)
s.arrow(840, 440, 840, 494); s.arrow(395, 540, 350, 490)
illus(s, "random12", 1040, 290, 752, "random play: the game, the controller, what the computer sees, and odds 1/12 for each of the 12 choices")
s.t(1040, 724, 752, f'Random play: <b style="color:{ACCENT}">561</b>  ·  the flag is at 3,161', 22)
s.t(128, 680, 880, f'<span style="color:{ACCENT}">≈ 2{sup("18")}</span>  bits in one input', 56, INK, True, font=GS)
s.t(128, 760, 880, f'4 frames × 84 × 84 pixels × 8 bits = 225,792 ≈ 2{sup("18")}', 34, INK, True)
s.t(128, 812, 880, f'different inputs possible: 256{sup("28,224")} = (2{sup("8")}){sup("28,224")} = 2{sup("225,792")}', 22)
for i, (bg_, lbl) in enumerate([("12", "the action space: 12 button combinations in total"), ("1M", "the training budget: 1M decisions for every agent, fixed, not until it wins")]):
    x = 128 + i * 470
    s.t(x, 870, 140, bg_, 60, INK, True, font=GS)
    s.t(x + 150, 884, 300, lbl, 21)
slides.append(s)

# 3 classic -> deep
s = S("algos", PAPER2, "alt")
header(s, "From classic RL to deep RL", "A table is impossible, so a network learns it")
label_box(s, 128, 270, 520, 100, PAPER, big("Classic RL: a table Q(s, a)", 30) + sub("Bellman update, one row per state", BODY, 22), color=INK, line=LINE, radius=15)
s.arrow(660, 320, 760, 320, ACCENT)
s.t(772, 270, 300, f'2{sup("225,792")} rows?', 36, ACCENT, True, font=GS)
s.t(772, 330, 300, f'= 256{sup("28,224")}: one row per input', 20)
s.arrow(1080, 320, 1180, 320, ACCENT)
label_box(s, 1192, 270, 600, 100, INK, big("Deep RL: a CNN approximates it", 30) + sub("same network body for both algorithms", SOFT, 22), radius=15)
for col, (name, kind, out, params) in enumerate([
        ("Double DQN", "value-based", "Q(s, a) for 12 buttons → press the highest", [("γ (discount)", "0.9"), ("learning rate", "2.5e-4"), ("batch", "32"), ("replay memory", "100k moves"), ("target network sync", "every 10k steps"), ("ε-greedy exploration", "ε 1 → 0.05 in 100k steps")]),
        ("PPO", "policy gradient", "π(a | s) over 12 buttons → sample one", [("γ (discount)", "0.99"), ("GAE λ", "0.95"), ("learning rate", "2.5e-4"), ("rollout", "8 games × 128 steps"), ("minibatch / epochs", "256 / 4"), ("exploration", "samples its odds, no ε")])]):
    x = 128 + col * 852
    s.b(x, 410, 812, 560, PAPER, 28)
    s.t(x + 40, 436, 400, name, 44, INK, True, font=GS)
    s.t(x + 440, 450, 330, kind, 26, ACCENT, True, "right")
    s.t(x + 40, 506, 740, out, 26, INK)
    for k, (p_, v_) in enumerate(params):
        yy = 570 + k * 62
        s.b(x + 40, yy + 50, 732, 2, LINE)
        s.t(x + 40, yy + 8, 380, p_, 26)
        s.t(x + 400, yy + 8, 372, v_, 28, INK, True, "right")
footer(s, "Starting values; both 1M steps, the same CNN, clip 0.1 for PPO. At test time every agent gets ε = 0.05.")
slides.append(s)

def tuning(sid, bg, cls, eyebrow, title, rows, ill, alt, cap, rowh):
    s = S(sid, bg, cls)
    header(s, eyebrow, title)
    bars(s, rows, y0=420, rowh=rowh, bx=560, sc=0.15, x_lab=88, w_lab=460)
    legend(s, 960, [(SOFT, "before"), (ACCENT, "the change that helped most"), (ACCENT, "orange text = the setting that differs")])
    illus(s, ill, 1060, 290, 732, alt)
    s.t(1060, 712, 732, cap, 22)
    poster, video = V["i_humanpad"]
    s.img(1060, 760, 408, 240, poster, "Human baseline: one of 40 games at the keyboard, with the buttons pressed", video, radius=6)
    s.t(1490, 790, 300, f'<b style="color:{BLUE}">Human</b><br>one of 40 games at the keyboard, with the buttons pressed<br><b style="color:{INK}">1,159 on average</b>', 22)
    slides.append(s)

tuning("ddqn", PAPER, "", "Tuning Double DQN · 12 buttons", "Which settings helped?",
       [("Tutorial ε (slow)", 391, GRAY, CH("ε still 0.78 at 1M") + " · γ 0.9 · 1-step · no dueling"),
        ("Fast ε", 916, SOFT, CH("ε → 0.05 in 100k") + " · γ 0.9 · 1-step · no dueling"),
        ("Fast ε + γ 0.99", 976, SOFT, "ε → 0.05 in 100k · " + CH("γ 0.99") + " · 1-step · no dueling"),
        ("Fast ε + 3-step + dueling", 2349, ACCENT, "ε → 0.05 in 100k · γ 0.9 · " + CH("3-step · dueling"))],
       "b12dqn3", "DDQN with 3-step returns and dueling: game, controller, what it sees, its value for each of the 12 choices",
       f'<b style="color:{INK}">DDQN, 3-step + dueling</b>  ·  its value per choice, presses the highest', 130)
tuning("ppo", PAPER2, "alt", "Tuning PPO · 12 buttons", "Which settings helped?",
       [("Original", 572, GRAY, "γ 0.99 · reward ÷ 15 · minibatch 256"),
        ("Reward normalised", 1568, SOFT, "γ 0.99 · " + CH("reward: running scale") + " · minibatch 256"),
        ("γ = 0.9, minibatch 128", 1894, ACCENT, CH("γ 0.9") + " · reward ÷ 15 · " + CH("minibatch 128"))],
       "b12ppo", "PPO with gamma 0.9: game, controller, what it sees, its odds for each of the 12 choices",
       f'<b style="color:{INK}">PPO, γ = 0.9, minibatch 128</b>  ·  its odds per choice', 150)

# 6 map: how
s = S("map", PAPER)
header(s, "Our idea · 1", "Shrink the state: a map of objects")
s.img(128, 290, 384, 360, A["frame"], "A frame of level 1-1: Mario, a Goomba, blocks and the ground", radius=0)
grid = json.load(open(os.path.join(MY, "grid.json"))); SZ = 24; gx, gy = 560, 314
s.b(gx, gy, 16 * SZ, 13 * SZ, EMPTY)
for r, row in enumerate(grid):
    for c, v in enumerate(row):
        if v: s.b(gx + c * SZ + 1, gy + r * SZ + 1, SZ - 2, SZ - 2, {1: SLATE, 2: ACCENT, 3: BLUE}[v])
s.arrow(520, 470, 552, 470)
s.t(128, 672, 830, f'<b style="color:{SLATE}">solid</b>  ·  <b style="color:{ACCENT}">enemy</b>  ·  <b style="color:{BLUE}">Mario</b>  ·  empty', 26)
s.t(1040, 290, 760, "NOT A NETWORK: READ FROM THE GAME’S MEMORY", 24, ACCENT, True, extra="letter-spacing:.04em")
for i, (a_, b_) in enumerate([("Deterministic", "same frame → same map; nothing is trained"), ("One cell", "one 16 × 16-pixel block of the game"), ("Size", "13 × 16 = 208 cells per frame, × 4 frames = 832"), ("Kinds", "blocks: the game’s collision table · enemies: its 5 enemy slots · Mario: his position")]):
    y = 340 + i * 86
    s.t(1040, y, 240, a_, 28, INK, True)
    s.t(1280, y + 2, 520, b_, 23)
s.b(128, 760, 1664, 200, INK, 20)
s.t(180, 784, 900, f'<span style="color:{SOFT}">4 × 13 × 16 × 4 = 3,328 </span><span style="color:{ACCENT_HI}">≈ 2{sup("12")}</span>', 52, PAPER, True, font=GS)
s.t(180, 862, 900, f'kinds × rows × columns × frames: one map ≈ 2{sup("12")} numbers, a picture ≈ 2{sup("18")} bits<br>different maps possible: 4{sup("832")} = 2{sup("1,664")} (pictures: 2{sup("225,792")})', 24, SOFT)
s.t(1100, 820, 640, "Same look in every level and every colour. The catch: it reads memory, a camera could not.", 28, PAPER, True)
slides.append(s)

# 7 map results
s = S("mapres", PAPER2, "alt")
header(s, "Our idea · 1 · results", "With the map, every learner gets better")
# the 6 games are one grid video (a presented slide plays at most 4 clips at once)
s.img(128, 290, 872, 600, "27267ccad9c7bb145124ee2e4d4480f6", "Six games side by side: human; DDQN, PPO gamma 0.9 and PPO reward-normalised from the picture; PPO gamma 0.9 and PPO reward-normalised from the map", "da9b39f8d5075d511c67084b0ddaa6dd", radius=10)
for k, (nm, sc_, key, col) in enumerate([("Human", "1,159", "human", BLUE), ("DDQN · picture", "2,349", "b12dqn3", SLATE), ("PPO γ 0.9 · picture", "1,894", "b12ppo", SLATE),
                                         ("PPO, reward normalised · picture", "1,568", "b12ppon", SLATE), ("PPO γ 0.9 · map", "1,936", "b12ppomap", ACCENT), ("PPO, reward normalised · map", "2,512", "b12ppomapn", ACCENT)]):
    x, y = 128 + (k % 3) * 300, 290 + (k // 3) * 345
    s.t(x, y + 255 + 8, 272, f'<b style="color:{col}">{nm}</b><br><b style="color:{INK};font-size:28px">{sc_}</b>', 21, BODY)
illus(s, "b12map", 1040, 280, 752, "DDQN reading the map: game, controller, the 13 by 16 map it sees, its value for each of the 12 choices")
mini_chart(s, [("Human", 1159, BLUE), ("DDQN first · picture", 916, SOFT), ("DDQN first · map", 1334, ACCENT), ("PPO norm. · picture", 1568, SOFT), ("PPO γ 0.9 · picture", 1894, SOFT), ("PPO γ 0.9 · map", 1936, ACCENT), ("DDQN · picture", 2349, SOFT),
               ("PPO norm. · map", 2512, ACCENT), ("DDQN · map (right)", 2651, ACCENT)], 1040, 742, 230, 430, rowh=25, bh=18)
slides.append(s)

# 8 weight editing idea
s = S("wsp", PAPER)
header(s, "Our idea · 3", "A language model edits the weights by hand")
s.b(128, 280, 800, 600, PAPER2, 30)
s.t(168, 304, 720, "THE NETWORK IS JUST NUMBERS", 24, ACCENT, True, extra="letter-spacing:.04em")
random.seed(7)
for r in range(9):
    for c in range(12):
        v = random.random(); ed = (r, c) in {(1, 3), (2, 7), (4, 4), (4, 5), (6, 9), (7, 2)}
        s.b(168 + c * 60, 360 + r * 44, 52, 36, ACCENT if ed else ("#C9D3E3" if v > .5 else EMPTY))
s.t(168, 770, 720, f'<span style="color:{ACCENT}">■</span> <b style="color:{INK}">weights Claude chose to change</b><br>out of 1.69M; no gradients, no training', 24)
for i, (a_, b_) in enumerate([("1 · Read", "the weights and the game rules"), ("2 · Edit", "change some weights, and say why"), ("3 · Test", "the edited network plays 30 practice games → average score"), ("4 · Keep or undo", "score up: keep the edit · down: undo it · then round 2 … up to 10")]):
    y = 280 + i * 130; dk = i == 1
    label_box(s, 1000, y, 792, 104, INK if dk else PAPER2, big(a_, 30) + sub(b_, SOFT if dk else BODY, 22), color=PAPER if dk else INK, line=None if dk else LINE, radius=15)
    if i < 3: s.arrow(1396, y + 106, 1396, y + 128)
s.t(1000, 810, 792, f'<b style="color:{INK}">Practice games</b> are only for its own checking. The final score uses 30 other games, run by a separate program.<br><b style="color:{INK}">Repair</b> starts from a trained network; <b style="color:{INK}">from zero</b> from all-zero weights.', 22)
footer(s, "Weight-space programming: Takehi, Teoh, Zhang, Khattab (MIT CSAIL), blog post, 2 Nov 2026. Our use: Mario, from the picture and the map.")
slides.append(s)

# 9 repair
s = S("repair", PAPER2, "alt")
header(s, "Our idea · 3 · repair", "Repairing a trained network")
illus(s, "b12fm3", 128, 270, 900, "Fable's best repair of the map DDQN: game, controller, the map it sees, its value for each choice")
s.t(128, 784, 900, f'<b style="color:{INK}">Best repair: Fable on the map DDQN</b>  <b style="color:{ACCENT}">2,126</b>', 22)
s.img(1100, 270, 570, 474, "8009a47765b437ce47c87d3c4b20830e", "Four games side by side: picture DDQN unedited, after Opus repair, after Fable repair; map DDQN unedited", "675efe11a4a0c5f02b7082c91ea97b17", radius=10)
for k, (nm, sc_, key, col, star) in enumerate([("Picture · unedited", "830", "b12ddqn", SLATE, ""), ("Picture · Opus repair", "990", "b12opus", ACCENT, ""),
                                               ("Picture · Fable repair", "991", "b12f3", ACCENT, ""), ("Map · unedited", "1,267", "b12gridbase", SLATE, "")]):
    x, y = 1100 + (k % 2) * 350, 270 + (k // 2) * 268
    s.t(x, y + 206 + 8, 220 + 120, f'<b style="color:{col}">{nm}</b>  <b style="color:{INK}">{sc_}{star}</b>', 19, BODY)
mini_chart(s, [("Picture · unedited", 830, SOFT), ("Picture · Opus repair", 990, ACCENT), ("Picture · Fable repair", 991, ACCENT), ("Map · unedited", 1267, SOFT), ("Map · Fable repair", 2126, ACCENT)],
           1100, 862, 250, 330, rowh=24, bh=16, title="Score on 1-1, 12 buttons")
slides.append(s)

# 10 from zero
s = S("zero", PAPER)
header(s, "Our idea · 3 · from zero", "It can write the whole network from zero")
s.t(128, 262, 1664, f'It got an empty network (all weights 0) and wrote all 1.86M weights: <b style="color:{INK}">map in → a value per button → press the highest</b><br>No training, but not one shot: write → test on practice games → rewrite, up to 10 rounds.', 24, INK)
bars(s, [("3 hand-set rules (reference)", 1807, SOFT, "jump at a wall, enemy or pit; else run right"), ("Fable 5.2, from zero", 2834, ACCENT, ""), ("Opus 5.5, from zero", 3030, ACCENT, "")], y0=530, rowh=72, bh=44)
for k, (nm, sc_, key) in enumerate([("3 hand-set rules", "1,807", "b12rules"), ("Fable, from zero", "2,834", "b12zero"), ("Opus, from zero", "3,030", "b12warp")]):
    x = 128 + k * 580
    clip(s, key, x, 760, 260, f"{nm}: one game", h=244)
    s.t(x + 276, 790, 260, f'<b style="color:{INK}">{nm}</b><br><b style="color:{ACCENT};font-size:34px">{sc_}</b>', 26)
slides.append(s)

# 11 everything
s = S("end", INK, "dark")
header(s, "Everything on level 1-1 · 12 buttons", "Human vs AI: who plays Mario best?", dark=True)
bars(s, [("DDQN, first settings", 916, SOFT, ""), ("PPO, γ = 0.9", 1894, SOFT, ""), ("DDQN, 3-step + dueling", 2349, SOFT, ""),
         ("Exact planner", 1365, ACCENT_HI, ""), ("Picture + 5 numbers", 2439, ACCENT_HI, ""), ("PPO normalised · map", 2512, ACCENT_HI, ""), ("DDQN · map", 2651, ACCENT_HI, ""),
         ("AI repairs the map DDQN", 2126, PEACH, ""), ("AI from zero · Fable", 2834, PEACH, ""), ("AI from zero · Opus", 3030, PEACH, "")],
     y0=380, rowh=54, bh=38, dark=True, gap_after=(3, 7), sc=0.215)
for k, (cat, nm, key, col) in enumerate([("Course RL, tuned", "DDQN 3-step + dueling, picture · 2,349", "b12dqn3", SOFT), ("Our state: the map", "DDQN reading the map · 2,651", "b12map", ACCENT_HI), ("Written by a language model", "Opus, from zero · 3,030", "b12warp", PEACH)]):
    y = 262 + k * 262
    clip(s, key, 1500, y, 200, f"{nm}: one game", dark=True, h=188)
    s.t(1500, y + 192, 320, f'<b style="color:{col}">{cat}</b><br><span style="font-size:17px;color:{SOFT}">{nm}</span>', 19)
legend(s, 1000, [(SOFT, "course RL, tuned"), (ACCENT_HI, "our state"), (PEACH, "written by a language model")], dark=True)
slides.append(s)

# extra
s = S("extra", INK, "dark")
s.t(128, 380, 1664, "Extra", 150, PAPER, True, font=GS)
s.t(128, 600, 1664, "If there is time: squeezing the picture into 32 numbers · a black sky · new levels · planning with no network", 40, SOFT)
slides.append(s)

# E1 compression
s = S("compress", PAPER)
header(s, "Extra · our compression", "Squeeze the picture into 32 numbers")
for i, (t_, c_) in enumerate([("4 frames", PAPER2), ("encoder", INK), ("32 numbers", ACCENT), ("PPO / DDQN", PAPER2)]):
    x = 128 + i * 340
    label_box(s, x, 270, 300, 80, c_, big(t_, 28), color=INK if c_ == PAPER2 else PAPER, line=LINE if c_ == PAPER2 else None, radius=18)
    if i < 3: s.arrow(x + 304, 310, x + 336, 310)
s.t(128, 360, 1360, "Trained to predict the next code from the current code + button (the future, not the picture).", 24)
bars(s, [("DINOv2 + value iteration", 631, SOFT, "a ready-made image model"), ("Encoder-decoder + PPO", 1300, SOFT, "redraws the picture"),
         ("Next-code compression + PPO", 1599, ACCENT, "predicts the next code"), ("Next-code compression + AI (Fable)", 2207, PEACH2, "a remembered route")], y0=560, rowh=100)
clip(s, "b12enc", 1520, 300, 272, "Next-code compression with PPO: one game", "Next-code compression + PPO<br>first run, a median game")
s.t(1520, 650, 272, f'<b style="color:{INK}">What the AI found</b><br>The 32 numbers follow the camera, hardly Mario. With a black sky: 1,599 → 591.', 22)
slides.append(s)

# E2 black sky
s = S("blacksky", PAPER2, "alt")
header(s, "Extra · a small change", "Paint the sky black: the picture agents break")
bars(s, [("DDQN · blue sky", 2349, SOFT, ""), ("DDQN · black sky", 467, ACCENT, ""), ("PPO · blue sky", 1894, SOFT, ""), ("PPO · black sky", 623, ACCENT, ""),
         ("map · black sky", 2651, BLUE, "")], y0=400, rowh=96, x_lab=128, w_lab=380, bx=540, sc=0.3, gap_after=(2, 4))
for k, (nm, key) in enumerate([("Picture DDQN, black sky: stands still", "b12dqn3skyT"), ("Map DDQN, black sky: reaches the flag", "b12mapsky")]):
    clip(s, key, 1520, 290 + k * 340, 272, nm, nm, h=255)
footer(s, "Why: CNN filters respond to pixel values; the sky is most of the screen.")
slides.append(s)

# E3 new levels
s = S("newlevels", PAPER)
header(s, "Extra · 7 levels never trained on", "Who transfers? Simple rules win")
bars(s, [("DDQN 3-step + dueling", 331, SOFT, ""), ("PPO γ = 0.9", 427, SOFT, ""), ("DDQN · map", 487, ACCENT, ""), ("PPO · map, 22 levels", 693, ACCENT, "trained on 22 other levels"),
         ("AI repairs the map DDQN", 441, PEACH2, ""), ("AI from zero · Opus", 511, PEACH2, ""), ("AI from zero · Fable", 632, PEACH2, ""), ("3 hand-set rules", 728, INK, "")],
     y0=360, rowh=70, bh=44, sc=0.9, refs=[(285, "random play", "285", GRAY)], gap_after=(4, 7))
side_clip(s, "b12map22n", "The 22-level map agent<br>on level 2-1, never trained")
footer(s, "Mean furthest x on 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 (30 games each). The human and the public researcher played 1-1 only.")
slides.append(s)

# E4 planner
s = S("planner", PAPER2, "alt")
header(s, "Extra · planning", "No network: count the game, then solve the table")
for i, (a_, b_) in enumerate([("1 · Read 5 numbers", "x, y, speed, in the air, nearest enemy = one cell"), ("2 · Count", "1M steps: next cell + reward per button"), ("3 · Solve", "value iteration: the best button for every cell")]):
    x = 128 + i * 560; mid = i == 1
    label_box(s, x, 270, 520, 120, PAPER if mid else INK, big(a_, 30) + sub(b_, BODY if mid else SOFT, 21), color=INK if mid else PAPER, line=LINE if mid else None, radius=15)
    if i < 2: s.arrow(x + 524, 330, x + 556, 330)
bars(s, [("Value iteration, cells = map", 667, SOFT, "the object map as the cell"), ("Exact planner, 5 numbers", 1365, ACCENT, "x, y, speed, air, enemy"),
         ("Picture CNN + the 5 numbers", 2439, ACCENT, "3-step + dueling · picture only: 2,349")], y0=560, rowh=120, bx=560, sc=0.145, w_lab=420)
illus(s, "b12cells", 1040, 430, 752, "the exact planner: game, controller, the five numbers it reads, the table's choice")
slides.append(s)

assert len(slides) == len(NOTES) == 16, (len(slides), len(NOTES))
os.makedirs(os.path.join(OUT, "slides"), exist_ok=True)
for f in os.listdir(os.path.join(OUT, "slides")):
    os.remove(os.path.join(OUT, "slides", f))
for sl, note in zip(slides, NOTES):
    open(os.path.join(OUT, "slides", sl.id + ".html"), "w", encoding="utf-8").write(sl.html(note))
dj = json.load(open(os.path.join(OUT, "deck.json"), encoding="utf-8"))
dj["title"] = "Mario RL: Human vs AI"; dj["order"] = [sl.id for sl in slides]; dj["cover"] = "cover"
dj["sections"] = {
    "s1": {"description": "Part 1 (slides 1-3): the setting and the two course algorithms. Part 2 (slides 4-5): tuning DDQN and PPO with 12 buttons.", "start": "cover"},
    "s2": {"description": "Part 3 (slides 6-7): our map. Part 4 (slides 8-11): a language model repairs or writes the network, then everything on one chart.", "start": "map"},
    "s3": {"description": "Extra, only if there is time: our 32-number compression, the black sky, the 7 never-seen levels, planning with no network.", "start": "extra"}}
json.dump(dj, open(os.path.join(OUT, "deck.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("wrote", [sl.id for sl in slides])
