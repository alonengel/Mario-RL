"""Mario-RL talk v5 (31.12.26, Baruh's notes of 2026-12-28 + Michelle's request; J16 bars filled). Was v4 ( Baruh's notes of 2026-12-27: powers of 2, full illustrations, "human", clips everywhere)
Was: Mario-RL talk v3 (31.12.26): 12 buttons only. 11 main slides (~10 min), then EXTRA slides.

Every bar chart: final networks on 1-1 (30 games, eps 0.05, random start 0-30, seed 1000), three dashed
reference lines (random play, Michelle, the best public agent) and a small clip on the right.
AI bars = mean of the best 2 of 3 attempts (Baruh's choice, 2026-12-26); since 2026-12-29 not explained on the slides (Baruh: no attempt wording).
python-pptx; run with the scratch pptx venv.
"""
import json, os, sys
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement

D = os.path.dirname(os.path.abspath(__file__))
X = os.environ.get("MARIO_TALK_MEDIA", r"A:/Users/baruh/Desktop/baruh/CS/claude/Claude Workspaces/Reinforcement Learning/agent-workspace/explainer-course")
IMG, CLIP, MY, NEW = X + "/img/", X + "/clips/", D + "/img/", D + "/clips3/"
NEW4, ILL = D + "/clips4/", D + "/illus/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "/mario-rl-talk-v5.pptx"

INK, PAPER, PAPER2 = "14213D", "FBFBF8", "EEF1F6"
BODY, ACCENT, ACCENT_HI, SOFT, LINE = "4A5568", "C2410C", "F08A4B", "BFCCE0", "D5DBE5"
GRAY, SLATE, BLUE, EMPTY, GREEN = "9AA5B8", "5B6577", "2563A8", "E3E8F0", "2F7D4F"
FONT = "Arial"

def rgb(h): return RGBColor.from_string(h)
def px(v): return Emu(int(round(v * 914400 / 144)))  # 1920 px = 13.333 in

prs = Presentation()
prs.slide_width, prs.slide_height = px(1920), px(1080)
BLANK = prs.slide_layouts[6]

def slide(bg, notes):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(bg)
    s.notes_slide.notes_text_frame.text = notes
    s._bg = bg
    return s

def text(s, x, y, w, h, runs, size=32, color=BODY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts}). size in half-points."""
    tb = s.shapes.add_textbox(px(x), px(y), px(w), px(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(runs if isinstance(runs, list) else [runs]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run(); r.text = t; f = r.font
            f.name = FONT; f.size = Pt(o.get("size", size) / 2)
            f.bold = o.get("bold", bold); f.color.rgb = rgb(o.get("color", color))
            if o.get("sup"): r.font._element.set("baseline", "30000")
    return tb

def box(s, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None, line=None, name=None, dash=False, lw=1.5):
    r = s.shapes.add_shape(shape, px(x), px(y), px(w), px(h))
    if fill: r.fill.solid(); r.fill.fore_color.rgb = rgb(fill)
    else: r.fill.background()
    r.shadow.inherit = False
    if line:
        r.line.color.rgb = rgb(line); r.line.width = Pt(lw)
        if dash: r.line.dash_style = 4
    else: r.line.fill.background()
    if radius is not None: r.adjustments[0] = radius
    if name: r.name = name
    return r

def label_box(s, x, y, w, h, fill, t, size=32, color=PAPER, bold=True, radius=0.18, line=None):
    r = box(s, x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE, radius, line)
    tf = r.text_frame; tf.margin_left = tf.margin_right = px(14); tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, para in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        for tt, o in ([(para, {})] if isinstance(para, str) else para):
            rr = p.add_run(); rr.text = tt; f = rr.font; f.name = FONT
            f.size = Pt(o.get("size", size) / 2); f.bold = o.get("bold", bold); f.color.rgb = rgb(o.get("color", color))
    return r

def arrow(s, x1, y1, x2, y2, color=INK, width=2.5):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(width)
    ln = c.line._get_or_add_ln(); tail = OxmlElement("a:tailEnd"); tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med"); ln.append(tail)
    return c

def vline(s, x, y1, y2, color=INK, width=2, dash=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x), px(y1), px(x), px(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(width)
    if dash: c.line.dash_style = 4
    return c

def header(s, eyebrow, title, dark=False):
    text(s, 128, 100, 1664, 30, eyebrow.upper(), size=24, bold=True, color=ACCENT_HI if dark else ACCENT)
    text(s, 128, 142, 1664, 100, title, size=68, bold=True, color=PAPER if dark else INK)

def footer(s, t, dark=False):
    text(s, 128, 996, 1664, 34, t, size=22, color=SOFT if dark else BODY, name="Source")

def picture(s, path, x, y, w, h, alt):
    p = s.shapes.add_picture(path, px(x), px(y), px(w), px(h)); p._element.nvPicPr.cNvPr.set("descr", alt); return p

def movie(s, clip, poster, x, y, w, h, alt):
    m = s.shapes.add_movie(clip, px(x), px(y), px(w), px(h), poster_frame_image=poster, mime_type="video/mp4")
    m._element.nvPicPr.cNvPr.set("descr", alt); return m

def side_clip(s, name, caption, dark=False, new=False):
    """The small example game on the right edge of every chart slide (x 1520-1792)."""
    c, p = (NEW + name + ".mp4", NEW + "p_" + name + ".jpg") if new else (CLIP + name + ".mp4", IMG + "p_" + name + ".jpg")
    flat = lambda q: q if isinstance(q, str) else "".join(t for t, _ in q)
    alt = " · ".join(flat(q) for q in caption) if isinstance(caption, list) else caption
    movie(s, c, p, 1520, 300, 272, 255, "Example game: " + alt)
    text(s, 1520, 566, 272, 140, caption, size=22, color=SOFT if dark else BODY)

# reference lines: every chart, 1-1, 12 buttons
REFS = [(561, "random play", "561", GRAY), (1159, "human", "1,159", BLUE), (1742, "best public researcher", "1,742", GREEN)]
PENDING = "result coming: Alon is running it"

def bars(s, rows, y0=330, rowh=78, bh=50, bx=700, sc=0.235, x_lab=128, w_lab=548, dark=False, refs=REFS, gap_after=(), flag=False, bg=None):
    """rows: (label, value or None = pending, colour, small line under the label or '').
    Horizontal bars on one scale. Dashed reference lines are drawn first, so bars and numbers sit on top."""
    bg = bg or getattr(s, "_bg", INK if dark else PAPER)
    ys, y = [], y0
    for i in range(len(rows)):
        if i in gap_after: y += 22
        ys.append(y); y += rowh
    top, bot = y0 - 64, ys[-1] + bh + 12
    lines = [(v, name + " ", val, col) for v, name, val, col in refs] + ([(3161, "flag ", "3,161", ACCENT_HI)] if flag else [])
    for k, (v, name, val, col) in enumerate(lines):
        xx = bx + v * sc
        vline(s, xx, top + 30, bot, color=col, width=2.25)
        close = len(lines) > 1 and min(abs(lines[i][0] - lines[i + 1][0]) * sc for i in range(len(lines) - 1)) < 200
        text(s, xx - 130, top - 4 - (36 * k if close else (36 if k == 1 else 0)), 260, 30, [[(name, {"bold": False}), (val, {"bold": True})]],
             size=20, color=(SOFT if dark and col != ACCENT_HI else col), align=PP_ALIGN.CENTER)
    for (lab, v, col, sub), y in zip(rows, ys):
        text(s, x_lab, y + (2 if sub else 9), w_lab, 34, lab, size=26, bold=True, color=PAPER if dark else INK, align=PP_ALIGN.RIGHT)
        if sub: text(s, x_lab, y + 36, w_lab, 28, sub, size=20, color=SOFT if dark else BODY, align=PP_ALIGN.RIGHT)
        if v is None:
            box(s, bx, y, 380, bh, bg, line=SLATE, dash=True, lw=2)
            text(s, bx + 16, y + 10, 360, 34, PENDING, size=22, bold=False, color=SLATE)
        else:
            box(s, bx, y, v * sc, bh, col)
            lab_v = f"{v:,}"
            t = text(s, bx + v * sc + 6, y + 5, 19 * len(lab_v) + 14, 40, lab_v, size=30, bold=True, color=PAPER if dark else INK)
            t.fill.solid(); t.fill.fore_color.rgb = rgb(bg)  # hides the dashed lines behind the number
            tf = t.text_frame; tf.margin_left = tf.margin_right = px(6); tf.word_wrap = False
    return ys


def pw(base, exp, size, color, bold=True):
    """A power written with a raised exponent: [(base), (exp, sup)]."""
    return [(base, {"color": color, "bold": bold}), (exp, {"color": color, "bold": bold, "sup": True})]

def clip(s, path, poster, x, y, w, caption, alt, dark=False, h=None, size=22):
    """A game clip (512 × 480 → h = w × 0.9375) with a caption under it."""
    h = h or int(round(w * 480 / 512))
    movie(s, path, poster, x, y, w, h, alt)
    if caption: text(s, x, y + h + 8, w, 70, caption, size=size, color=SOFT if dark else BODY)
    return y + h

def illus(s, name, x, y, w, alt):
    """The full illustration (game + controller + what the computer sees + its 12 choices), 960 × 540."""
    h = int(round(w * 540 / 960))
    box(s, x - 4, y - 4, w + 8, h + 8, None, line=LINE, lw=1.5)
    movie(s, ILL + f"i_{name}.mp4", ILL + f"p_i_{name}.jpg", x, y, w, h, "Full illustration: " + alt)
    return y + h

def legend_line(s, y, items, dark=False):
    runs = []
    for col, t in items: runs += [("■ ", {"color": col}), (t + "    ", {})]
    text(s, 128, y, 1300, 30, [runs], size=22, color=PAPER if dark else BODY)

N3 = lambda nm: (NEW + nm + ".mp4", NEW + "p_" + nm + ".jpg")          # v3 clips
N4 = lambda nm: (NEW4 + nm + ".mp4", NEW4 + "p_" + nm + ".jpg")        # v4 clips
HC = lambda nm: (CLIP + nm + ".mp4", IMG + "p_" + nm + ".jpg")
PIX, MAPN = "2^225,792", "2^1,664"


SUP = lambda t, c=INK, b=True: (t, {"sup": True, "color": c, "bold": b})
R = lambda t, c=INK, b=True: (t, {"color": c, "bold": b})
CH = lambda t: (t, {"bold": True, "color": ACCENT})           # a changed setting, highlighted
SAME = lambda t: (t, {})

def mini_chart(s, rows, x, y, w_lab, w_bar, rowh=34, bh=22, refs=REFS, title=None, dark=False):
    """A small bar chart with a scale 0-3,161 (the flag), dashed reference lines, values at the bar ends."""
    if title: text(s, x, y - 36, w_lab + w_bar + 80, 30, title, size=20, bold=True, color=ACCENT)
    bx, sc = x + w_lab + 12, w_bar / 3161
    bot = y + len(rows) * rowh
    for v, nm, val, col in refs:
        vline(s, bx + v * sc, y - 4, bot, color=col, width=1.5)
    for i, (lab, v, col) in enumerate(rows):
        yy = y + i * rowh
        text(s, x, yy + 1, w_lab, 26, lab, size=19, bold=True, color=INK, align=PP_ALIGN.RIGHT)
        box(s, bx, yy + 3, v * sc, bh, col)
        t = text(s, bx + v * sc + 4, yy, 16 * len(f"{v:,}") + 12, 28, f"{v:,}", size=20, bold=True, color=INK)
        t.fill.solid(); t.fill.fore_color.rgb = rgb(s._bg); tf = t.text_frame; tf.margin_left = tf.margin_right = px(4); tf.word_wrap = False
    box(s, bx, bot + 2, w_bar, 2, SLATE)
    for tv in (0, 1000, 2000, 3000):
        box(s, bx + tv * sc - 1, bot + 2, 2, 8, SLATE)
        text(s, bx + tv * sc - 40, bot + 10, 80, 24, f"{tv:,}", size=17, color=BODY, align=PP_ALIGN.CENTER)
    text(s, bx - 120, bot + 34, w_bar + 260, 24, [[("┆ ", {"color": GRAY}), ("random 561   ", {}), ("┆ ", {"color": BLUE}), ("human 1,159   ", {}), ("┆ ", {"color": GREEN}), ("best researcher 1,742", {})]], size=17, color=BODY)

# =========================================================================== MAIN
# 1 cover
s = slide(INK, "20 seconds. Mario RL: human versus AI. We taught agents to play Super Mario from the screen with the course algorithms, compared them with a person and with the best published agent, and then let a language model write the network itself.")
picture(s, D + "/cover_bg.png", 0, 0, 1920, 1080, "Level 1-1 of Super Mario Bros.: Mario jumps over a Goomba")
text(s, 128, 150, 1100, 30, "INTRODUCTION TO REINFORCEMENT LEARNING · UNIVERSITY OF HAIFA", size=24, bold=True, color=ACCENT_HI)
text(s, 128, 210, 1000, 330, [[("Mario RL:", {})], [("Human vs AI", {"color": ACCENT_HI})]], size=132, bold=True, color=PAPER)
text(s, 128, 800, 1000, 60, "Baruh · Michelle · Alon · Ori", size=44, bold=True, color=PAPER)
text(s, 128, 870, 1000, 50, "Prof. Teddy Lazebnik · 31.12.26", size=32, color=SOFT)

# 2 setting
s = slide(PAPER, "1 minute. The loop: state, network, action, reward. The state is the last 4 frames, because one frame shows where Mario is but not how fast or in which direction he moves. Each frame is 84 by 84 pixels, gray, 256 levels per pixel, that is 8 bits. So one input is 4 times 84 times 84 pixels times 8 bits: 225,792 bits, about 2 to the 18. The number of different inputs that can appear is much bigger: 256 to the 28,224, which is 2 to the 225,792. The action space is the 12 button combinations of the game. The reward: plus for every step toward the flag, minus for the time used, minus 15 when Mario dies. So it pays to go right, fast, and not to die. Every agent trains for exactly one million decisions, a fixed budget, not until it wins. The clip: random play, every button has odds 1 in 12; it reaches 561 of 3,161, the flag.")
header(s, "The setting", "Why Mario is hard for RL")
for i in range(4):
    picture(s, MY + f"s{i+1}.png", 128 + i * 20, 290 + i * 20, 150, 150, f"Gray game frame {i+1} of 4")
text(s, 128, 520, 250, 120, [[("State s", {"bold": True, "color": INK})], "the last 4 frames: one frame shows where Mario is, not how fast he moves"], size=20)
arrow(s, 350, 365, 390, 365)
label_box(s, 400, 300, 230, 130, INK, [[("CNN", {"size": 44})], [("1.69M weights", {"size": 22, "bold": False, "color": SOFT})]], radius=0.12)
arrow(s, 640, 365, 680, 365)
label_box(s, 690, 300, 300, 130, PAPER2, [[("Action a", {"size": 34, "color": INK})], [("1 of 12 button combos", {"size": 22, "bold": False, "color": BODY})]], radius=0.12, line=LINE)
label_box(s, 400, 500, 590, 120, "FBE9DF", [[("Reward r", {"bold": True, "color": ACCENT})], [("+ moving toward the flag  − time used  − 15 if Mario dies", {"bold": False, "color": INK, "size": 22})]], size=26, radius=0.15)
arrow(s, 840, 440, 840, 494); arrow(s, 395, 540, 350, 490)
illus(s, "random12", 1040, 290, 752, "random play: the game, the controller, what the computer sees, and odds 1/12 for each of the 12 choices")
text(s, 1040, 724, 752, 30, [[("Random play: ", {}), ("561", {"bold": True, "color": ACCENT}), ("  ·  the flag is at 3,161", {})]], size=22)
text(s, 128, 680, 880, 50, [[("≈ 2", {"bold": True, "color": ACCENT}), SUP("18", ACCENT), ("  bits in one input", {"bold": True, "color": INK})]], size=56)
text(s, 128, 760, 880, 44, [[R("4 frames × 84 × 84 pixels × 8 bits = 225,792 ≈ 2"), SUP("18")]], size=34)
text(s, 128, 812, 880, 30, [[("different inputs possible: 256", {}), ("28,224", {"sup": True}), (" = (2", {}), ("8", {"sup": True}), (")", {}), ("28,224", {"sup": True}), (" = 2", {}), ("225,792", {"sup": True})]], size=22)
for i, (big, lbl) in enumerate([("12", "the action space: 12 button combinations in total"), ("1M", "the training budget: 1M decisions for every agent, fixed, not until it wins")]):
    x = 128 + i * 470
    text(s, x, 870, 140, 90, big, size=60, bold=True, color=INK)
    text(s, x + 150, 884, 300, 80, lbl, size=21)

# 3 classic -> deep
s = slide(PAPER2, "1 minute. Classic RL from the course keeps a table: Q of state and action, updated by the Bellman equation. Here a table would need one row per possible input: 256 to the 28,224, which is 2 to the 225,792 rows. So a network replaces it. Double DQN is value-based: it outputs a value for each of the 12 buttons and presses the highest; it explores epsilon-greedy, epsilon from 1 down to 0.05 in the first 100,000 steps; it learns from a replay memory and a slower target network. PPO is a policy gradient: it outputs odds for each button and samples one, so it explores by itself without epsilon; it learns from fresh games, 8 at a time. At test time every agent gets epsilon 0.05.")
header(s, "From classic RL to deep RL", "A table is impossible, so a network learns it")
label_box(s, 128, 270, 520, 100, PAPER, [[("Classic RL: a table Q(s, a)", {"size": 30, "color": INK})], [("Bellman update, one row per state", {"size": 22, "bold": False, "color": BODY})]], radius=0.15, line=LINE)
arrow(s, 660, 320, 760, 320, color=ACCENT)
text(s, 772, 270, 300, 60, [[R("2", ACCENT), SUP("225,792", ACCENT), R(" rows?", ACCENT)]], size=36)
text(s, 772, 330, 300, 60, [[SAME("= 256"), (("28,224"), {"sup": True}), SAME(": one row per input")]], size=20)
arrow(s, 1080, 320, 1180, 320, color=ACCENT)
label_box(s, 1192, 270, 600, 100, INK, [[("Deep RL: a CNN approximates it", {"size": 30})], [("same network body for both algorithms", {"size": 22, "bold": False, "color": SOFT})]], radius=0.15)
for col, (name, kind, out, params) in enumerate([
        ("Double DQN", "value-based", "Q(s, a) for 12 buttons → press the highest", [("γ (discount)", "0.9"), ("learning rate", "2.5e-4"), ("batch", "32"), ("replay memory", "100k moves"), ("target network sync", "every 10k steps"), ("ε-greedy exploration", "ε 1 → 0.05 in 100k steps")]),
        ("PPO", "policy gradient", "π(a | s) over 12 buttons → sample one", [("γ (discount)", "0.99"), ("GAE λ", "0.95"), ("learning rate", "2.5e-4"), ("rollout", "8 games × 128 steps"), ("minibatch / epochs", "256 / 4"), ("exploration", "samples its odds, no ε")])]):
    x = 128 + col * 852
    box(s, x, 410, 812, 560, PAPER, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
    text(s, x + 40, 436, 400, 60, name, size=44, bold=True, color=INK)
    text(s, x + 440, 450, 330, 40, kind, size=26, bold=True, color=ACCENT, align=PP_ALIGN.RIGHT)
    text(s, x + 40, 506, 740, 40, out, size=26, color=INK)
    for k, (p, v) in enumerate(params):
        yy = 570 + k * 62
        box(s, x + 40, yy + 50, 732, 2, LINE)
        text(s, x + 40, yy + 8, 380, 40, p, size=26)
        text(s, x + 400, yy + 8, 372, 40, v, size=28, bold=True, color=INK, align=PP_ALIGN.RIGHT)
footer(s, "Starting values; both 1M steps, the same CNN, clip 0.1 for PPO. At test time every agent gets ε = 0.05.")

def tuning(bg, notes, eyebrow, title, rows, ill, alt, cap, rowh):
    s = slide(bg, notes)
    header(s, eyebrow, title)
    bars(s, rows, y0=420, rowh=rowh, bx=560, sc=0.15, x_lab=88, w_lab=460)
    legend_line(s, 960, [(SOFT, "before"), (ACCENT, "the change that helped most"), (ACCENT, "orange text = the setting that differs")])
    illus(s, ill, 1060, 290, 732, alt)
    text(s, 1060, 712, 732, 30, cap, size=22)
    movie(s, ILL + "i_humanpad.mp4", ILL + "p_i_humanpad.jpg", 1060, 760, 408, 240, "Human baseline: one of 40 games at the keyboard, with the buttons pressed")
    text(s, 1490, 790, 300, 150, [[("Human", {"bold": True, "color": BLUE})], "one of 40 games at the keyboard, with the buttons pressed", [("1,159 on average", {"bold": True, "color": INK})]], size=22)
    return s

tuning(PAPER, "1 minute. Double DQN with 12 buttons. Under every bar: all four settings, the one that differs in orange. The tutorial's epsilon shrinks so slowly that it is still 0.78 after a million steps: the agent keeps pressing random buttons and reaches only 391, below random play. A fast epsilon, down to 0.05 in 100,000 steps: 916. A discount of 0.99 instead of 0.9 gives 976, about the same; the runs differ by more than that. Then two changes together: three-step returns, so the reward reaches the jump that earned it sooner, and a dueling head: 2,349, above the human and the best public researcher. On the right, the agent itself: what it sees, its value for each of the 12 buttons, and the controller. Below, the human, with the buttons she pressed.",
       "Tuning Double DQN · 12 buttons", "Which settings helped?",
       [("Tutorial ε (slow)", 391, GRAY, [[CH("ε still 0.78 at 1M"), SAME(" · γ 0.9 · 1-step · no dueling")]]),
        ("Fast ε", 916, SOFT, [[CH("ε → 0.05 in 100k"), SAME(" · γ 0.9 · 1-step · no dueling")]]),
        ("Fast ε + γ 0.99", 976, SOFT, [[SAME("ε → 0.05 in 100k · "), CH("γ 0.99"), SAME(" · 1-step · no dueling")]]),
        ("Fast ε + 3-step + dueling", 2349, ACCENT, [[SAME("ε → 0.05 in 100k · γ 0.9 · "), CH("3-step · dueling")]])],
       "b12dqn3", "DDQN with 3-step returns and dueling: game, controller, what it sees, its value for each of the 12 choices",
       [[("DDQN, 3-step + dueling", {"bold": True, "color": INK}), ("  ·  its value per choice, presses the highest", {})]], 130)

tuning(PAPER2, "1 minute. PPO with 12 buttons, from the original setting: gamma 0.99, the reward divided by 15, minibatch 256: 572, about random play. Normalising the reward with a running scale while it learns keeps the value targets steady: 1,568. Gamma 0.9 together with minibatch 128: 1,894, above the best public researcher. Under every bar all three settings, the changed ones in orange. On the right, PPO's odds for each of the 12 buttons.",
       "Tuning PPO · 12 buttons", "Which settings helped?",
       [("Original", 572, GRAY, [[SAME("γ 0.99 · reward ÷ 15 · minibatch 256")]]),
        ("Reward normalised", 1568, SOFT, [[SAME("γ 0.99 · "), CH("reward: running scale"), SAME(" · minibatch 256")]]),
        ("γ = 0.9, minibatch 128", 1894, ACCENT, [[CH("γ 0.9"), SAME(" · reward ÷ 15 · "), CH("minibatch 128")]])],
       "b12ppo", "PPO with gamma 0.9: game, controller, what it sees, its odds for each of the 12 choices",
       [[("PPO, γ = 0.9, minibatch 128", {"bold": True, "color": INK}), ("  ·  its odds per choice", {})]], 150)

# 6 map: how
s = slide(PAPER, "1 minute. Our main idea: shrink what the agent has to look at. Instead of pixels, a 13 by 16 map of what is where. It is not a network and nothing is trained: every frame we read the game's own memory, so the same frame always gives the same map. One cell is one 16 by 16 pixel block of the game. Blocks come from the collision table the game uses, enemies from its five enemy slots, Mario from his position. Four kinds per cell, that is 2 bits; 13 times 16 is 208 cells per frame, times 4 frames is 832 cells. So one map is 4 kinds times 13 times 16 times 4 frames: 3,328, about 2 to the 12, against about 2 to the 18 for the picture. The number of different maps is 4 to the 832, 2 to the 1,664, against 2 to the 225,792 pictures. It looks the same in every level and every colour. The catch: it reads memory, a camera could not.")
header(s, "Our idea · 1", "Shrink the state: a map of objects")
picture(s, MY + "frame3x.png", 128, 290, 384, 360, "A frame of level 1-1: Mario, a Goomba, blocks and the ground")
grid = json.load(open(MY + "grid.json")); S = 24; gx, gy = 560, 314
box(s, gx, gy, 16 * S, 13 * S, EMPTY, name="Object map")
for r, row in enumerate(grid):
    for c, v in enumerate(row):
        if v: box(s, gx + c * S + 1, gy + r * S + 1, S - 2, S - 2, {1: SLATE, 2: ACCENT, 3: BLUE}[v])
arrow(s, 520, 470, 552, 470)
text(s, 128, 672, 830, 40, [[("solid", {"bold": True, "color": SLATE}), ("  ·  ", {}), ("enemy", {"bold": True, "color": ACCENT}), ("  ·  ", {}), ("Mario", {"bold": True, "color": BLUE}), ("  ·  empty", {})]], size=26)
text(s, 1040, 290, 760, 40, "NOT A NETWORK: READ FROM THE GAME’S MEMORY", size=24, bold=True, color=ACCENT)
for i, (a, b2) in enumerate([("Deterministic", "same frame → same map; nothing is trained"), ("One cell", "one 16 × 16-pixel block of the game"), ("Size", "13 × 16 = 208 cells per frame, × 4 frames = 832"), ("Kinds", "blocks: the game’s collision table · enemies: its 5 enemy slots · Mario: his position")]):
    y = 340 + i * 86
    text(s, 1040, y, 240, 50, a, size=28, bold=True, color=INK)
    text(s, 1280, y + 2, 520, 84, b2, size=23)
box(s, 128, 760, 1664, 200, INK, MSO_SHAPE.ROUNDED_RECTANGLE, 0.1)
text(s, 180, 784, 900, 80, [[R("4 × 13 × 16 × 4 = 3,328 ", SOFT), R("≈ 2", ACCENT_HI), SUP("12", ACCENT_HI)]], size=52)
text(s, 180, 862, 900, 80, [[("kinds × rows × columns × frames: one map ≈ 2", {}), ("12", {"sup": True}), (" numbers, a picture ≈ 2", {}), ("18", {"sup": True}), (" bits", {})], [("different maps possible: 4", {}), ("832", {"sup": True}), (" = 2", {}), ("1,664", {"sup": True}), (" (pictures: 2", {}), ("225,792", {"sup": True}), (")", {})]], size=24, color=SOFT)
text(s, 1100, 800, 640, 130, "Same look in every level and every colour. The catch: it reads memory, a camera could not.", size=28, bold=True, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)

# 7 map results
s = slide(PAPER2, "1 minute. Same learners, same settings, only the state changes. On the left, the others with their scores: the human, and each learner on the picture and on the map. PPO normalised means PPO with the reward normalised by a running scale, the bar from the previous slide. With the map every learner improves, and PPO normalised jumps from 1,568 to 2,512. On the right the best one, DDQN reading the map, with what it sees: the map, not the picture. The small chart puts all of them on one scale, up to the flag.")
header(s, "Our idea · 1 · results", "With the map, every learner gets better")
cells7 = [("Human", "1,159", HC("human"), BLUE), ("DDQN · picture", "2,349", N3("b12dqn3"), SLATE), ("PPO γ 0.9 · picture", "1,894", HC("b12ppo"), SLATE),
          ("PPO, reward normalised · picture", "1,568", N4("b12ppon"), SLATE), ("PPO γ 0.9 · map", "1,936", N4("b12ppomap"), ACCENT), ("PPO, reward normalised · map", "2,512", N4("b12ppomapn"), ACCENT)]
for k, (nm, sc_, (cp, pp), col) in enumerate(cells7):
    x, y = 128 + (k % 3) * 300, 290 + (k // 3) * 345
    clip(s, cp, pp, x, y, 272, [[(nm, {"bold": True, "color": col})], [(sc_, {"bold": True, "color": INK, "size": 28})]], f"{nm}: one game, mean score {sc_}", size=21)
illus(s, "b12map", 1040, 280, 752, "DDQN reading the map: game, controller, the 13 by 16 map it sees, its value for each of the 12 choices")
mini_chart(s, [("Human", 1159, BLUE), ("DDQN first · picture", 916, SOFT), ("DDQN first · map", 1334, ACCENT), ("PPO norm. · picture", 1568, SOFT), ("PPO γ 0.9 · picture", 1894, SOFT), ("PPO γ 0.9 · map", 1936, ACCENT), ("DDQN · picture", 2349, SOFT),
               ("PPO norm. · map", 2512, ACCENT), ("DDQN · map (right)", 2651, ACCENT)], 1040, 742, 230, 430, rowh=25, bh=18)

# 8 weight editing: idea
s = slide(PAPER, "45 seconds. The third idea. Normally a network learns by gradient descent: millions of games nudge all its weights a little. Here a language model, Claude, gets the weights as numbers, the rules of the game, and a tool that plays games. One round: it chooses some weights and changes them, saying why. Then the edited network plays 30 practice games and the tool reports its average score. If the score went up, the edit stays; if it went down, the model undoes it. Then the next round, up to 10 rounds. The practice games are only for the model's own checking; the final score comes from 30 other games, run afterwards by a separate program. Repair starts from a trained network; from zero starts from all zeros. The idea is from MIT CSAIL, November 2026, called weight-space programming.")
header(s, "Our idea · 3", "A language model edits the weights by hand")
box(s, 128, 280, 800, 600, PAPER2, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
text(s, 168, 304, 720, 40, "THE NETWORK IS JUST NUMBERS", size=24, bold=True, color=ACCENT)
import random as _r
_r.seed(7)
for r in range(9):
    for c in range(12):
        v = _r.random(); edited = (r, c) in {(1, 3), (2, 7), (4, 4), (4, 5), (6, 9), (7, 2)}
        box(s, 168 + c * 60, 360 + r * 44, 52, 36, ACCENT if edited else ("C9D3E3" if v > .5 else "E3E8F0"))
text(s, 168, 770, 720, 90, [[("■ ", {"color": ACCENT}), ("weights Claude chose to change", {"color": INK, "bold": True})], "out of 1.69M; no gradients, no training"], size=24)
steps = [("1 · Read", "the weights and the game rules"), ("2 · Edit", "change some weights, and say why"), ("3 · Test", "the edited network plays 30 practice games → average score"), ("4 · Keep or undo", "score up: keep the edit · down: undo it · then round 2 … up to 10")]
for i, (a, b4) in enumerate(steps):
    y = 280 + i * 130
    label_box(s, 1000, y, 792, 104, INK if i == 1 else PAPER2, [[(a, {"size": 30, "color": PAPER if i == 1 else INK})], [(b4, {"size": 22, "bold": False, "color": SOFT if i == 1 else BODY})]], radius=0.15, line=None if i == 1 else LINE)
    if i < 3: arrow(s, 1396, y + 106, 1396, y + 128)
text(s, 1000, 810, 792, 120, [[("Practice games", {"bold": True, "color": INK}), (" are only for its own checking. The final score uses 30 other games, run by a separate program.", {})], [("Repair", {"bold": True, "color": INK}), (" starts from a trained network; ", {}), ("from zero", {"bold": True, "color": INK}), (" from all-zero weights.", {})]], size=22)
footer(s, "Weight-space programming: Takehi, Teoh, Zhang, Khattab (MIT CSAIL), blog post, 2 Nov 2026. Our use: Mario, from the picture and the map.")

# 9 repair
s = slide(PAPER2, "1 minute. Repair: start from a trained network that is not very good, and let the model edit it. The big clip is the best repair, Fable on the map DDQN: 2,126. On the right the starting networks and the other repairs. The small chart: the picture DDQN goes from 830 to about 990 with either model; the map DDQN from 1,267 to 2,126, above the best public researcher. No random edit of the same size passed the same bar, so it is not luck.")
header(s, "Our idea · 3 · repair", "Repairing a trained network")
illus(s, "b12fm3", 128, 270, 900, "Fable's best repair of the map DDQN: game, controller, the map it sees, its value for each choice")
text(s, 128, 784, 900, 30, [[("Best repair: Fable on the map DDQN  ", {"bold": True, "color": INK}), ("2,126", {"bold": True, "color": ACCENT})]], size=22)
for k, (nm, sc_, (cp, pp), col) in enumerate([("Picture DDQN, unedited", "830", HC("b12ddqn"), SLATE), ("Picture DDQN, Opus repair", "990", HC("b12opus"), ACCENT),
                                              ("Picture DDQN, Fable repair", "991", N4("b12f3"), ACCENT), ("Map DDQN, unedited", "1,267", N4("b12gridbase"), SLATE)]):
    x, y = 1100 + (k % 2) * 350, 270 + (k // 2) * 268
    clip(s, cp, pp, x, y, 220, [[(nm.replace("Picture DDQN, ", "Picture · ").replace("Map DDQN, ", "Map · ") + "  ", {"bold": True, "color": col}), (sc_, {"bold": True, "color": INK})]], f"{nm}: one game, score {sc_}", h=206, size=19)
mini_chart(s, [("Picture · unedited", 830, SOFT), ("Picture · Opus repair", 990, ACCENT), ("Picture · Fable repair", 991, ACCENT), ("Map · unedited", 1267, SOFT), ("Map · Fable repair", 2126, ACCENT)],
           1100, 862, 250, 330, rowh=24, bh=16, title="Score on 1-1, 12 buttons")

# 10 from zero
s = slide(PAPER, "1 minute. From zero: we gave the model an empty network, every weight zero, and it wrote all of them. What it wrote is the same kind of network as our map DDQN: the map goes in, a value for each of the 12 buttons comes out, and the agent presses the highest. There is no training, but it is not one shot: it writes, tests on practice games, and rewrites, up to 10 rounds. The yardstick, fixed before: a reference network with three hand-set rules, jump next to a wall, an enemy or a pit, otherwise run right: 1,807. Fable reaches 2,834, Opus 3,030; Opus even takes the warp pipe. Opus is two sessions; its third was stopped by the model's safety filter. Honest limit: the models know Mario from their own training.")
header(s, "Our idea · 3 · from zero", "It can write the whole network from zero")
text(s, 128, 262, 1664, 80, [[("It got an empty network (all weights 0) and wrote all 1.86M weights: ", {"color": INK}), ("map in → a value per button → press the highest", {"bold": True, "color": INK})],
                            [("No training, but not one shot: write → test on practice games → rewrite, up to 10 rounds.", {})]], size=24)
bars(s, [("3 hand-set rules (reference)", 1807, SOFT, "jump at a wall, enemy or pit; else run right"), ("Fable 5.2, from zero", 2834, ACCENT, ""), ("Opus 5.5, from zero", 3030, ACCENT, "")], y0=530, rowh=72, bh=44)
for k, (nm, sc_, (cp, pp)) in enumerate([("3 hand-set rules", "1,807", N4("b12rules")), ("Fable, from zero", "2,834", HC("b12zero")), ("Opus, from zero", "3,030", HC("b12warp"))]):
    x = 128 + k * 580
    clip(s, cp, pp, x, 760, 260, None, f"{nm}: one game", h=244)
    text(s, x + 276, 790, 260, 120, [[(nm, {"bold": True, "color": INK})], [(sc_, {"bold": True, "color": ACCENT, "size": 34})]], size=26)

# 11 everything
s = slide(INK, "1 minute. Everything on one chart, all with 12 buttons. Lines: random play, the human, the best public researcher. One clip per category on the right. Tuning moved the course algorithms from about the human's level to above the published agent. Changing the state helped more than changing the algorithm. And a language model, with no training, wrote the best network of all. Limits: three runs per row, the map reads memory, and the models know Mario. Then: extra slides if there is time.")
header(s, "Everything on level 1-1 · 12 buttons", "Human vs AI: who plays Mario best?", dark=True)
bars(s, [("DDQN, first settings", 916, SOFT, ""), ("PPO, γ = 0.9", 1894, SOFT, ""), ("DDQN, 3-step + dueling", 2349, SOFT, ""),
         ("Exact planner", 1365, ACCENT_HI, ""), ("Picture + 5 numbers", 2439, ACCENT_HI, ""), ("PPO normalised · map", 2512, ACCENT_HI, ""), ("DDQN · map", 2651, ACCENT_HI, ""),
         ("AI repairs the map DDQN", 2126, "FFD2B3", ""), ("AI from zero · Fable", 2834, "FFD2B3", ""), ("AI from zero · Opus", 3030, "FFD2B3", "")],
     y0=380, rowh=54, bh=38, dark=True, gap_after=(3, 7), sc=0.215)
for k, (cat, nm, (cp, pp), col) in enumerate([("Course RL, tuned", "DDQN 3-step + dueling, picture · 2,349", N3("b12dqn3"), SOFT), ("Our state: the map", "DDQN reading the map · 2,651", HC("b12map"), ACCENT_HI), ("Written by a language model", "Opus, from zero · 3,030", HC("b12warp"), "FFD2B3")]):
    y = 262 + k * 262
    clip(s, cp, pp, 1500, y, 200, None, f"{nm}: one game", dark=True, h=188)
    text(s, 1500, y + 192, 320, 60, [[(cat, {"bold": True, "color": col})], [(nm, {"size": 17, "color": SOFT})]], size=19)
legend_line(s, 1000, [(SOFT, "course RL, tuned"), (ACCENT_HI, "our state"), ("FFD2B3", "written by a language model")], dark=True)

# =========================================================================== EXTRA
s = slide(INK, "Only if there is time. The main talk ends on the previous slide.")
text(s, 128, 380, 1664, 160, "Extra", size=150, bold=True, color=PAPER)
text(s, 128, 600, 1664, 120, "If there is time: squeezing the picture into 32 numbers · a black sky · new levels · planning with no network", size=40, color=SOFT)

# E1 compression
s = slide(PAPER, "Extra, 45 seconds. The other way to shrink the state, from pixels only: squeeze the picture into 32 numbers. Our encoder is trained to predict the next code from the current code and the button. Controls: DINOv2, a ready-made image model, and a plain encoder-decoder. PPO on our code reaches 1,599, above the encoder-decoder, 1,300, but below the full picture, 1,894. Fable, writing a network on our code, found that the 32 numbers follow the camera, hardly Mario: 2,207, a remembered route that breaks with a black sky.")
header(s, "Extra · our compression", "Squeeze the picture into 32 numbers")
for i, (t, c) in enumerate([("4 frames", PAPER2), ("encoder", INK), ("32 numbers", ACCENT), ("PPO / DDQN", PAPER2)]):
    x = 128 + i * 340
    label_box(s, x, 270, 300, 80, c, t, size=28, color=INK if c == PAPER2 else PAPER, line=LINE if c == PAPER2 else None, radius=0.2)
    if i < 3: arrow(s, x + 304, 310, x + 336, 310)
text(s, 128, 360, 1360, 34, "Trained to predict the next code from the current code + button (the future, not the picture).", size=24)
bars(s, [("DINOv2 + value iteration", 631, SOFT, "a ready-made image model"), ("Encoder-decoder + PPO", 1300, SOFT, "redraws the picture"),
         ("Next-code compression + PPO", 1599, ACCENT, "predicts the next code"), ("Next-code compression + AI (Fable)", 2207, "E8A27C", "a remembered route")], y0=560, rowh=100)
cp, pp = N4("b12enc")
clip(s, cp, pp, 1520, 300, 272, ["Next-code compression + PPO", "first run, a median game"], "Next-code compression with PPO: one game")
text(s, 1520, 650, 272, 300, [[("What the AI found", {"bold": True, "color": INK})], "The 32 numbers follow the camera, hardly Mario. With a black sky: 1,599 → 591."], size=22)

# E2 black sky
s = slide(PAPER2, "Extra, 45 seconds. Same level, same enemies, only the sky is black. The picture agents fall: DDQN from 2,349 to 467, PPO from 1,894 to 623. In the clip the picture DDQN stands still at the start. Why: a CNN's filters respond to pixel values and the sky is most of the screen, so a new colour shifts every feature. The map agent has no colours, so it plays exactly as before.")
header(s, "Extra · a small change", "Paint the sky black: the picture agents break")
bars(s, [("DDQN · blue sky", 2349, SOFT, ""), ("DDQN · black sky", 467, ACCENT, ""), ("PPO · blue sky", 1894, SOFT, ""), ("PPO · black sky", 623, ACCENT, ""),
         ("map · black sky", 2651, BLUE, "")], y0=400, rowh=96, x_lab=128, w_lab=380, bx=540, sc=0.3, gap_after=(2, 4))
for k, (nm, (cp, pp)) in enumerate([("Picture DDQN, black sky: stands still", N4("b12dqn3skyT")), ("Map DDQN, black sky: reaches the flag", N4("b12mapsky"))]):
    clip(s, cp, pp, 1520, 290 + k * 340, 272, [nm], nm, h=255)
footer(s, "Why: CNN filters respond to pixel values; the sky is most of the screen.")

# E3 new levels
s = slide(PAPER, "Extra, 45 seconds. The seven levels nobody trained on. Random play reaches 285. The tuned picture agents barely beat it. The map helps, most when trained on 22 levels. The AI networks fit level 1-1; the simple hand-set rules transfer best, 728.")
header(s, "Extra · 7 levels never trained on", "Who transfers? Simple rules win")
bars(s, [("DDQN 3-step + dueling", 331, SOFT, ""), ("PPO γ = 0.9", 427, SOFT, ""), ("DDQN · map", 487, ACCENT, ""), ("PPO · map, 22 levels", 693, ACCENT, "trained on 22 other levels"),
         ("AI repairs the map DDQN", 441, "E8A27C", ""), ("AI from zero · Opus", 511, "E8A27C", ""), ("AI from zero · Fable", 632, "E8A27C", ""), ("3 hand-set rules", 728, INK, "")],
     y0=360, rowh=70, bh=44, sc=0.9, refs=[(285, "random play", "285", GRAY)], gap_after=(4, 7))
side_clip(s, "b12map22n", ["The 22-level map agent", "on level 2-1, never trained"])
footer(s, "Mean furthest x on 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 (30 games each). The human and the public researcher played 1-1 only.")

# E4 planner (+ J17: CNN with the 5 numbers)
s = slide(PAPER2, "Extra, 1 minute. Planning with no network, model-based RL from the Bellman lectures. From memory we read five numbers, Mario's x and y, speed, in the air or not, and the nearest enemy: together they are one cell of a table. We play a million steps and count, for each cell and button, which cell comes next and what reward; then value iteration gives every cell its best button: 1,365. Then we gave the normal picture CNN these five numbers as an extra input: 2,439, against 2,349 for the same network on the picture alone. A small gain, within the spread of three seeds; the map is still best at 2,651.")
header(s, "Extra · planning", "No network: count the game, then solve the table")
for i, (a, b3) in enumerate([("1 · Read 5 numbers", "x, y, speed, in the air, nearest enemy = one cell"), ("2 · Count", "1M steps: next cell + reward per button"), ("3 · Solve", "value iteration: the best button for every cell")]):
    x = 128 + i * 560
    label_box(s, x, 270, 520, 120, INK if i != 1 else PAPER, [[(a, {"size": 30, "color": PAPER if i != 1 else INK})], [(b3, {"size": 21, "bold": False, "color": SOFT if i != 1 else BODY})]], radius=0.15, line=None if i != 1 else LINE)
    if i < 2: arrow(s, x + 524, 330, x + 556, 330)
bars(s, [("Value iteration, cells = map", 667, SOFT, "the object map as the cell"), ("Exact planner, 5 numbers", 1365, ACCENT, "x, y, speed, air, enemy"),
         ("Picture CNN + the 5 numbers", 2439, ACCENT, "3-step + dueling · picture only: 2,349")], y0=560, rowh=120, bx=560, sc=0.145, w_lab=420)
illus(s, "b12cells", 1040, 430, 752, "the exact planner: game, controller, the five numbers it reads, the table's choice")

prs.core_properties.title = "Mario RL: Human vs AI"
prs.save(OUT)
print(OUT, len(prs.slides))
