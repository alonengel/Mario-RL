"""Mario-RL talk v3 (31.12.26): 12 buttons only. 11 main slides (~10 min), then EXTRA slides.

Every bar chart: final networks on 1-1 (30 games, eps 0.05, random start 0-30, seed 1000), three dashed
reference lines (random play, Michelle, the best public agent) and a small clip on the right.
AI bars = mean of the best 2 of 3 attempts (Baruh's choice, 2026-12-26), labelled on the slide.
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
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "/mario-rl-talk-v3.pptx"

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
REFS = [(561, "random play", "561", GRAY), (1159, "Michelle (human)", "1,159", BLUE), (1742, "best public agent", "1,742", GREEN)]
PENDING = "Alon is running it (J16)"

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
        text(s, xx - 110, top - 4 - (30 if k == 1 else 0), 220, 30, [[(name, {"bold": False}), (val, {"bold": True})]],
             size=20, color=(SOFT if dark and col != ACCENT_HI else col), align=PP_ALIGN.CENTER)
    for (lab, v, col, sub), y in zip(rows, ys):
        text(s, x_lab, y + (2 if sub else 9), w_lab, 34, lab, size=26, bold=True, color=PAPER if dark else INK, align=PP_ALIGN.RIGHT)
        if sub: text(s, x_lab, y + 36, w_lab, 28, sub, size=20, color=SOFT if dark else BODY, align=PP_ALIGN.RIGHT)
        if v is None:
            box(s, bx, y, 430, bh, bg, line=ACCENT_HI if dark else ACCENT, dash=True, lw=2)
            text(s, bx + 16, y + 10, 400, 34, PENDING, size=24, bold=True, color=ACCENT_HI if dark else ACCENT)
        else:
            box(s, bx, y, v * sc, bh, col)
            lab_v = f"{v:,}"
            t = text(s, bx + v * sc + 6, y + 5, 19 * len(lab_v) + 14, 40, lab_v, size=30, bold=True, color=PAPER if dark else INK)
            t.fill.solid(); t.fill.fore_color.rgb = rgb(bg)  # hides the dashed lines behind the number
            tf = t.text_frame; tf.margin_left = tf.margin_right = px(6); tf.word_wrap = False
    return ys

# =========================================================================== MAIN
# 1 cover ---------------------------------------------------------------------
s = slide(INK, "20 seconds. “Mario RL: human versus AI. We taught agents to play Super Mario from the screen with the course algorithms, compared them with a person and with published agents, and then let a language model write the network itself.” All results today use all 12 button combinations of the game.")
picture(s, D + "/cover_bg.png", 0, 0, 1920, 1080, "Level 1-1 of Super Mario Bros.: Mario jumps over a Goomba")
text(s, 128, 150, 1100, 30, "INTRODUCTION TO REINFORCEMENT LEARNING · UNIVERSITY OF HAIFA", size=24, bold=True, color=ACCENT_HI)
text(s, 128, 210, 1000, 330, [[("Mario RL:", {})], [("Human vs AI", {"color": ACCENT_HI})]], size=132, bold=True, color=PAPER)
text(s, 128, 560, 900, 100, "Reinforcement learning on Super Mario Bros., all 12 button combinations", size=36, color=SOFT)
text(s, 128, 800, 1000, 60, "Baruh · Michelle · Alon · Ori", size=44, bold=True, color=PAPER)
text(s, 128, 870, 1000, 50, "Prof. Teddy Lazebnik · 31.12.26", size=32, color=SOFT)

# 2 the setting -----------------------------------------------------------------
s = slide(PAPER, "1 minute. The setting. The state is the last 4 frames, gray, 84 by 84, because one frame shows no speed. Each pixel has 256 values, so there are 256 to the power 28,224 possible inputs, about 10 to the 67,970. Most of them never appear in the game, but the network has to work on pixels, so no table can hold them: a CNN, 3 convolution layers and a 512 layer, 1.69 million weights, turns the frames into a score for each of the 12 buttons. A decision every 4 frames. Reward: moving right, minus time, minus 15 for dying, clipped to plus or minus 15 per step. Random play reaches 561 on level 1-1; the flag is at 3,161.")
header(s, "The setting", "Why Mario is hard for RL")
for i in range(4):
    picture(s, MY + f"s{i+1}.png", 128 + i * 26, 300 + i * 26, 200, 200, f"Gray game frame {i+1} of 4")
text(s, 128, 590, 330, 70, [[("State s", {"bold": True, "color": INK})], "last 4 frames · gray · 84 × 84"], size=22)
arrow(s, 440, 400, 500, 400)
label_box(s, 510, 330, 250, 140, INK, [[("CNN", {"size": 44})], [("3 conv + 512 · 1.69M weights", {"size": 20, "bold": False, "color": SOFT})]], radius=0.12)
arrow(s, 770, 400, 830, 400)
label_box(s, 840, 330, 260, 140, PAPER2, [[("12 buttons", {"size": 36, "color": INK})], [("a value or a probability each", {"size": 20, "bold": False, "color": BODY})]], radius=0.12, line=LINE)
arrow(s, 1110, 400, 1170, 400)
label_box(s, 1180, 330, 270, 140, PAPER2, [[("Game", {"size": 36, "color": INK})], [("1 decision per 4 frames", {"size": 20, "bold": False, "color": BODY})]], radius=0.12, line=LINE)
arrow(s, 1315, 480, 1315, 560)
label_box(s, 560, 560, 890, 90, "FBE9DF", [[("Reward r", {"bold": True, "color": ACCENT}), ("  = progress right − time − dying (±15 per step)", {"bold": False, "color": INK})]], size=26, radius=0.2)
arrow(s, 550, 605, 300, 560)
for i, (big, lbl) in enumerate([("10^67,970", "possible inputs: 256 values per pixel, 28,224 pixels"), ("12", "button combinations, every 4 frames"), ("1M", "steps of practice per agent")]):
    x = 128 + i * 470
    text(s, x, 720, 450, 90, big, size=72, bold=True, color=ACCENT if i == 0 else INK)
    text(s, x, 810, 430, 70, lbl, size=24)
side_clip(s, "random12", [[("Random play: ", {}), ("561", {"bold": True, "color": ACCENT})], "the flag is at 3,161"])
footer(s, "Most possible inputs never occur in the game, but the agent sees pixels, so a table of states is impossible: a network must generalise.")

# 3 classic RL -> DDQN and PPO ---------------------------------------------------
s = slide(PAPER2, "1 minute. Classic RL from the course keeps a table: Q of state and action, updated by the Bellman equation. With 10 to the 67,970 inputs there is no table, so a network replaces it. Two families. Double DQN is value-based: the network outputs Q for each of the 12 buttons and the agent presses the highest. It learns from a replay memory of old moves, and a second, slower target network scores the chosen button, which reduces overestimation. PPO is a policy gradient: the network outputs a probability for each button and samples. It learns only from fresh games, 8 at once, and clips every update so the policy moves a little at a time. Point at the parameters: these are our starting values; the next two slides change them one at a time.")
header(s, "From classic RL to deep RL", "A table is impossible, so a network learns it")
label_box(s, 128, 270, 520, 100, PAPER, [[("Classic RL: a table Q(s, a)", {"size": 30, "color": INK})], [("Bellman update, one row per state", {"size": 22, "bold": False, "color": BODY})]], radius=0.15, line=LINE)
arrow(s, 660, 320, 760, 320, color=ACCENT)
text(s, 772, 290, 300, 60, "10^67,970 rows?", size=30, bold=True, color=ACCENT)
arrow(s, 1080, 320, 1180, 320, color=ACCENT)
label_box(s, 1192, 270, 600, 100, INK, [[("Deep RL: a CNN approximates it", {"size": 30})], [("same network body for both algorithms", {"size": 22, "bold": False, "color": SOFT})]], radius=0.15)
for col, (name, kind, out, params) in enumerate([
        ("Double DQN", "value-based", "Q(s, a) for 12 buttons → press the highest", [("γ (discount)", "0.9"), ("learning rate", "2.5e-4"), ("batch", "32"), ("replay memory", "100k moves"), ("target network sync", "every 10k steps"), ("ε (exploration)", "1 → 0.05 in 100k steps")]),
        ("PPO", "policy gradient", "π(a | s) over 12 buttons → sample one", [("γ (discount)", "0.99"), ("GAE λ", "0.95"), ("learning rate", "2.5e-4"), ("rollout", "8 games × 128 steps"), ("minibatch / epochs", "256 / 4"), ("clip / entropy", "0.1 / 0.01")])]):
    x = 128 + col * 852
    box(s, x, 410, 812, 560, PAPER, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
    text(s, x + 40, 436, 400, 60, name, size=44, bold=True, color=INK)
    text(s, x + 440, 450, 330, 40, kind, size=26, bold=True, color=ACCENT, align=PP_ALIGN.RIGHT)
    text(s, x + 40, 506, 740, 40, out, size=26, color=INK)
    for k, (p, v) in enumerate(params):
        yy = 570 + k * 62
        box(s, x + 40, yy + 50, 732, 2, LINE)
        text(s, x + 40, yy + 8, 380, 40, p, size=26)
        text(s, x + 420, yy + 8, 352, 40, v, size=28, bold=True, color=INK, align=PP_ALIGN.RIGHT)
footer(s, "Starting values. Both: 1M agent steps, the same CNN. PPO’s learner sees the reward ÷ 15; the next slides change one value at a time.")

# 4 DDQN tuning ------------------------------------------------------------------
s = slide(PAPER, "1 minute. Double DQN, one change at a time, all with 12 buttons. Exploration: the tutorial’s epsilon decays so slowly that it is still 0.78 after a million steps, so the agent keeps pressing random buttons; ours falls to 0.05 in the first 100,000 steps and then uses what it learned. Discount: 0.9 instead of 0.99; Mario needs to plan the next few jumps, and nearer targets are steadier. Alon is running these two now, the bars come on the 29th. Then three-step returns and dueling: the reward moves back three steps per update instead of one, so it reaches the jump that earned it sooner. 916 to 2,349: above the person and above the best public agent.")
header(s, "Tuning Double DQN · 12 buttons", "One change at a time: did it help?")
bars(s, [("Tutorial ε", None, GRAY, "still 0.78 after 1M steps: mostly random"),
         ("γ = 0.99", None, GRAY, "plans ~100 steps ahead"),
         ("Ours: ε → 0.05, γ = 0.9", 916, SOFT, "explores 100k steps, then exploits"),
         ("+ 3-step returns + dueling", 2349, ACCENT, "reward moves back 3 steps per update")], y0=350, rowh=130)
side_clip(s, "b12dqn3", ["DDQN, 3-step + dueling", "first run, a median game"], new=True)
footer(s, "Final networks on 1-1, 30 games each, mean of 3 runs. Dashed: random play, Michelle (40 games, keyboard), best public agent (vietnh1009 PPO, its 7 buttons).")

# 5 PPO tuning ---------------------------------------------------------------------
s = slide(PAPER2, "1 minute. PPO, one change at a time from the original setting, which was gamma 0.99 and the reward divided by 15; Alon is running that one with 12 buttons now. Normalising the reward while it learns keeps the value targets on a steady scale: 1,568. Gamma 0.9 instead of 0.99, with minibatch 128: 1,894, above the best public agent. Each bar changes one thing from the original, they are not stacked.")
header(s, "Tuning PPO · 12 buttons", "One change at a time: did it help?")
bars(s, [("Original: γ 0.99, reward ÷ 15", None, GRAY, "the stage-2 setting"),
         ("Reward normalised", 1568, SOFT, "a running scale keeps targets steady"),
         ("γ = 0.9, minibatch 128", 1894, ACCENT, "shorter horizon, smaller batches")], y0=360, rowh=150)
side_clip(s, "b12ppo", ["PPO, γ = 0.9", "first run, a median game"])
footer(s, "Final networks on 1-1, 30 games each, mean of 3 runs. Each bar changes one thing from the original setting.")

# 6 the map: how ------------------------------------------------------------------------
s = slide(PAPER, "1 minute. Our main idea: shrink what the agent has to look at. Instead of pixels, a 13 by 16 map of what is where: solid, enemy, Mario. How we built it: no network was trained for it. We read the game’s own memory. The blocks come from the collision table the game itself uses, so clouds and hills are never in it. The enemies come from the game’s five enemy slots, with type and position, and Mario from his position. Four kinds, four frames. That is 4 to the power 832 possible inputs, about 10 to the 501, instead of 10 to the 67,970, and it looks the same in every level and in any colour. Said honestly: it reads memory, a camera could not.")
header(s, "Our idea · 1", "Shrink the state: a map of objects")
picture(s, MY + "frame3x.png", 128, 290, 384, 360, "A frame of level 1-1: Mario, a Goomba, blocks and the ground")
grid = json.load(open(MY + "grid.json")); S = 24; gx, gy = 560, 314
box(s, gx, gy, 16 * S, 13 * S, EMPTY, name="Object map")
for r, row in enumerate(grid):
    for c, v in enumerate(row):
        if v: box(s, gx + c * S + 1, gy + r * S + 1, S - 2, S - 2, {1: SLATE, 2: ACCENT, 3: BLUE}[v])
arrow(s, 520, 470, 552, 470)
text(s, 128, 672, 830, 40, [[("solid", {"bold": True, "color": SLATE}), ("  ·  ", {}), ("enemy", {"bold": True, "color": ACCENT}), ("  ·  ", {}), ("Mario", {"bold": True, "color": BLUE}), ("  ·  13 × 16 cells · 4 frames", {})]], size=26)
text(s, 1040, 290, 760, 40, "BUILT FROM THE GAME’S MEMORY · NO TRAINING", size=24, bold=True, color=ACCENT)
for i, (a, b) in enumerate([("Blocks", "the collision table the game itself uses: no clouds, no hills"), ("Enemies", "the game’s 5 enemy slots: type and position"), ("Mario", "his position: small 1 cell, big 2 cells")]):
    y = 345 + i * 100
    text(s, 1040, y, 220, 50, a, size=32, bold=True, color=INK)
    text(s, 1260, y + 2, 540, 90, b, size=26)
box(s, 128, 760, 1664, 200, INK, MSO_SHAPE.ROUNDED_RECTANGLE, 0.1)
text(s, 180, 790, 760, 80, [[("10^67,970", {"color": SOFT}), ("  →  ", {"color": SOFT}), ("10^501", {"color": ACCENT_HI})]], size=72, bold=True)
text(s, 180, 880, 760, 50, "possible inputs: pixels → map (4 kinds, 832 cells over 4 frames)", size=24, color=SOFT)
text(s, 1000, 800, 740, 130, "Same look in every level and every colour. The catch: it reads memory, a camera could not.", size=30, bold=True, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)

# 7 the map: results ------------------------------------------------------------------
s = slide(PAPER2, "1 minute. Same learners, same settings, only the state changes. With the map, every learner is at or above the best public agent, and PPO with a normalised reward jumps from 1,568 to 2,512. The map DDQN reaches 2,651 and the flag in about two thirds of the games. On level 1-2, which none of them trained on, the picture DDQN is at random play and the map DDQN more than doubles it: 319 to 719.")
header(s, "Our idea · 1 · results", "With the map, every learner gets better")
bars(s, [("DDQN 3-step + dueling · picture", 2349, SOFT, ""), ("DDQN 3-step + dueling · map", 2651, ACCENT, ""),
         ("PPO γ 0.9 · picture", 1894, SOFT, ""), ("PPO γ 0.9 · map", 1936, ACCENT, ""),
         ("PPO normalised · picture", 1568, SOFT, ""), ("PPO normalised · map", 2512, ACCENT, "")], y0=350, rowh=72, bh=46, gap_after=(2, 4))
side_clip(s, "b12map", ["DDQN reading the map", "first run, reaches the flag"])
footer(s, "Final networks on 1-1, 30 games, mean of 3 runs. Never-seen level 1-2: DDQN picture 319 → map 719 (random play 324).")

# 8 planner -----------------------------------------------------------------------------------
s = slide(PAPER, "45 seconds. Model-based RL, from the Bellman lectures, with no network at all. We group game states into cells: position, speed, in the air or not, nearest enemy. From a million steps of play we count which cell follows which button, and solve the table exactly with value iteration. It beats the person, 1,365, but not the best public agent. With 12 buttons each cell has 12 next moves to learn from the same million steps, six times more than with 2, so the table is thinner. Like the map, it reads memory.")
header(s, "Our idea · 2", "No network: count, then solve the table")
for i, (a, b) in enumerate([("states → cells", "position, speed, air, enemy"), ("count", "which cell follows which button"), ("value iteration", "solve the Bellman equation exactly")]):
    x = 128 + i * 470
    label_box(s, x, 270, 420, 120, INK, [[(a, {"size": 32})], [(b, {"size": 22, "bold": False, "color": SOFT})]], radius=0.15)
    if i < 2: arrow(s, x + 426, 330, x + 466, 330)
bars(s, [("Value iteration on the map", 667, SOFT, "cells = the object map"),
         ("Exact planner, fine cells", 1365, ACCENT, "position, speed, air, enemy")], y0=560, rowh=130)
box(s, 1520, 300, 272, 400, PAPER2, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
text(s, 1544, 324, 228, 360, [[("Why lower with 12 buttons?", {"bold": True, "color": INK})], "", "Each cell has 12 next moves to count from the same 1M steps: 6× more than with 2, so every count is thinner."], size=24)
footer(s, "Final policies on 1-1, 30 games, mean of 3 runs. Cells read from game memory; the table is built from 1M steps of ordinary play.")

# 9 AI repair ---------------------------------------------------------------------------------
s = slide(PAPER2, "1 minute. A different way to make a network: a language model edits its weights by hand. No gradients, no training. It gets the network, the rules of the game and a tool that plays 30 practice games; it edits, tests, and edits again, up to 10 times. The final score is on 30 new games. Repair starts from a trained network; the next slide starts from all zeros. The bars are the mean of the best two of three attempts. On the picture DDQN both models add about 160. On the map DDQN Fable adds about 860, to 2,126. No random edit of the same size passed the same bar.")
header(s, "Our idea · 3", "A language model edits the weights by hand")
steps = [("network weights", PAPER), ("Claude edits them", INK), ("30 practice games", PAPER), ("up to 10 rounds", PAPER)]
for i, (t, c) in enumerate(steps):
    x = 128 + i * 340
    label_box(s, x, 266, 300, 80, c, t, size=26, color=INK if c == PAPER else PAPER, line=LINE if c == PAPER else None, radius=0.2)
    if i < 3: arrow(s, x + 304, 306, x + 336, 306)
text(s, 128, 356, 1360, 34, "No gradients, no training. Final score on 30 new games.", size=24)
bars(s, [("Picture DDQN, unedited", 830, SOFT, ""), ("repaired by Opus 5.5", 990, ACCENT, "mean of the best 2 of 3"), ("repaired by Fable 5.2", 991, ACCENT, "mean of the best 2 of 3"),
         ("Map DDQN, unedited", 1267, SOFT, ""), ("repaired by Fable 5.2", 2126, ACCENT, "mean of the best 2 of 3")], y0=500, rowh=86, gap_after=(3,))
side_clip(s, "b12fixmap", ["Fable’s map repair", "attempt 1: 1,595"], new=True)
footer(s, "1-1, 30 new games per network. No random edit of the same size passed the same bar. Idea: weight-space programming (MIT CSAIL, 2026).")

# 10 written from zero ------------------------------------------------------------------------
s = slide(PAPER, "45 seconds, talk over the clip. Every weight starts at zero and the model writes them, as readable rules such as “pit edge ahead: jump”. Also iterative: write, test on practice games, write again. The bar fixed before: our own network of three hand-written rules, 1,807. Fable reaches 2,834, Opus 3,030; Opus takes the warp pipe. Mean of the best two of three; Opus’s third session was stopped by the model’s safety filter. Honest limit: the models know Mario from their own training.")
header(s, "Our idea · 3", "It can write a network from zero")
bars(s, [("Our 3 rules, written by hand", 1807, SOFT, "the bar fixed in advance"),
         ("Fable 5.2, from zero", 2834, ACCENT, "mean of the best 2 of 3"),
         ("Opus 5.5, from zero", 3030, ACCENT, "2 of 3; the 3rd was stopped")], y0=380, rowh=150, flag=True)
side_clip(s, "b12warp", ["Opus’s network", "takes the warp pipe"])
footer(s, "1-1, 30 games per network, reading the map. The models may know Mario from their own training.")

# 11 everything ---------------------------------------------------------------------------------
s = slide(INK, "1 minute. Everything on one chart, all with 12 buttons. Gray lines: random play, Michelle, the best public agent. Tuning moved the course algorithms from about Michelle’s level to above the published agent. Changing the state helped more than changing the algorithm. And a language model, with no training, wrote the best network of all. Limits: three runs per row, the map reads memory, and the models know Mario. Then: extra slides if there is time.")
header(s, "Everything on level 1-1 · 12 buttons", "Human vs AI: who plays Mario best?", dark=True)
bars(s, [("DDQN, first settings", 916, SOFT, ""), ("PPO, γ = 0.9", 1894, SOFT, ""), ("DDQN, 3-step + dueling", 2349, SOFT, ""),
         ("Exact planner", 1365, ACCENT_HI, ""), ("PPO normalised · map", 2512, ACCENT_HI, ""), ("DDQN · map", 2651, ACCENT_HI, ""),
         ("AI repairs the map DDQN", 2126, "FFD2B3", ""), ("AI from zero · Fable", 2834, "FFD2B3", ""), ("AI from zero · Opus", 3030, "FFD2B3", "")],
     y0=330, rowh=62, bh=44, dark=True, gap_after=(3, 6), flag=True)
side_clip(s, "human", [[("Michelle", {"bold": True, "color": PAPER})], "one of her 40 games"], dark=True)
text(s, 128, 950, 1300, 30, [[("■ ", {"color": SOFT}), ("course RL, tuned   ", {}), ("■ ", {"color": ACCENT_HI}), ("our state   ", {}), ("■ ", {"color": "FFD2B3"}), ("written by a language model", {})]], size=22, color=PAPER)
footer(s, "Final networks, 30 games, mean of 3 runs (AI: best 2 of 3). Michelle: 40 games, no random start. Map, planner and AI networks read memory.", dark=True)

# =========================================================================== EXTRA
s = slide(INK, "Only if there is time. The main talk ends on the previous slide.")
text(s, 128, 380, 1664, 160, "Extra", size=150, bold=True, color=PAPER)
text(s, 128, 560, 1664, 120, "If there is time: a black sky · the 7 new levels · squeezing the picture into 32 numbers", size=40, color=SOFT)

# E1 black sky -------------------------------------------------------------------------------------
s = slide(PAPER, "Extra, 45 seconds. Same level, same enemies, only the sky is black. The picture agents fall: DDQN from 2,349 to 467, PPO from 1,894 to 623. Why: a CNN’s filters respond to pixel values, the sky is most of the screen, so a new colour shifts every feature it computes. The agent learned what level 1-1 looks like, not what an enemy is. The map agent has no colours, so it does not move at all.")
header(s, "Extra · a small change", "Paint the sky black: the picture agents break")
picture(s, MY + "sky_normal.png", 128, 300, 260, 244, "Level 1-1 with its normal blue sky")
picture(s, MY + "sky_black.png", 128, 570, 260, 244, "The same moment of level 1-1 with a black sky")
bars(s, [("DDQN · blue sky", 2349, SOFT, ""), ("DDQN · black sky", 467, ACCENT, ""),
         ("PPO · blue sky", 1894, SOFT, ""), ("PPO · black sky", 623, ACCENT, ""),
         ("map · black sky", 2651, BLUE, "")], y0=380, rowh=86, x_lab=410, w_lab=270, gap_after=(2, 4))
box(s, 1520, 300, 272, 420, PAPER2, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
text(s, 1544, 324, 228, 380, [[("Why?", {"bold": True, "color": INK})], "", "CNN filters respond to pixel values. The sky is most of the screen, so a new colour shifts every feature. It learned the look of 1-1, not what an enemy is."], size=24)
footer(s, "Final networks on 1-1, 30 games, mean of 3 runs, 12 buttons. DDQN = 3-step + dueling; PPO = γ 0.9; map = DDQN 3-step + dueling on the map.")

# E2 new levels ---------------------------------------------------------------------------------------
s = slide(PAPER2, "Extra, 45 seconds. The seven levels nobody trained on. Random play reaches 285. The tuned picture agents barely beat it. The map helps, most when trained on 22 levels. The AI-written networks do well on 1-1 but transfer less than our three simple rules, which are the best here at 728. So the optimisations and the language model fit level 1-1; the simple, general rules transfer.")
header(s, "Extra · 7 levels never trained on", "Who transfers? Simple rules win")
bars(s, [("DDQN 3-step + dueling", 331, SOFT, ""), ("PPO γ = 0.9", 427, SOFT, ""), ("DDQN · map", 487, ACCENT, ""), ("PPO · map, 22 levels", 693, ACCENT, "trained on 22 other levels"),
         ("AI repairs the map DDQN", 441, "E8A27C", "mean of 3"), ("AI from zero · Opus", 511, "E8A27C", "mean of 2"), ("AI from zero · Fable", 632, "E8A27C", "mean of 3"), ("Our 3 rules, by hand", 728, INK, "")],
     y0=330, rowh=72, bh=44, sc=0.9, refs=[(285, "random play", "285", GRAY)], gap_after=(4, 7))
side_clip(s, "b12map22n", ["The 22-level map agent", "on level 2-1, never trained"])
footer(s, "Mean furthest x on 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 (30 games each), 12 buttons. Michelle and the public agent played 1-1 only.")

# E3 compression --------------------------------------------------------------------------------------
s = slide(PAPER, "Extra, 45 seconds. The other way to shrink the state, from pixels only: squeeze the picture into 32 numbers. Our encoder is trained to predict the next code from the current code and the button, so it should keep what matters for the future. A plain encoder-decoder and DINOv2 are the controls. PPO on our code reaches 1,599, above the encoder-decoder, 1,300, but below the full picture, 1,894. When Fable wrote a network on our code, it found that the 32 numbers follow the camera position, hardly Mario, so its networks are routes remembered by scenery: 2,207 on 1-1, and they break with a black sky.")
header(s, "Extra · our compression", "Squeeze the picture into 32 numbers")
for i, (t, c) in enumerate([("4 frames", PAPER2), ("encoder", INK), ("32 numbers", ACCENT), ("PPO / DDQN", PAPER2)]):
    x = 128 + i * 340
    label_box(s, x, 270, 300, 80, c, t, size=28, color=INK if c == PAPER2 else PAPER, line=LINE if c == PAPER2 else None, radius=0.2)
    if i < 3: arrow(s, x + 304, 310, x + 336, 310)
text(s, 128, 360, 1360, 34, "Trained to predict the next code from the current code + button (the future, not the picture).", size=24)
bars(s, [("DINOv2 + value iteration", 631, SOFT, "a ready-made image model"), ("Encoder-decoder + PPO", 1300, SOFT, "redraws the picture"),
         ("Our compression + PPO", 1599, ACCENT, "predicts the next code"), ("Our compression + AI (Fable)", 2207, "E8A27C", "best 2 of 3 · a remembered route")], y0=520, rowh=100)
box(s, 1520, 300, 272, 420, PAPER2, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
text(s, 1544, 324, 228, 380, [[("What the AI found", {"bold": True, "color": INK})], "", "The 32 numbers follow the camera position, hardly Mario. Black sky: our compression + PPO 1,599 → 591."], size=24)
footer(s, "Final networks on 1-1, 30 games, mean of 3 runs (9 for our compression + PPO), 12 buttons.")

prs.core_properties.title = "Mario RL: Human vs AI"
prs.save(OUT)
print(OUT, len(prs.slides))
