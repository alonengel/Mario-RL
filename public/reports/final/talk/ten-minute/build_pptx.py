"""Mario-RL 10-minute talk v2: visual, RL story on 1-1 first, then our innovations. python-pptx."""
import json, os, random, sys
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement

D = os.path.dirname(os.path.abspath(__file__))
X = os.environ.get("MARIO_TALK_MEDIA", r"A:/Users/baruh/Desktop/baruh/CS/claude/Claude Workspaces/Reinforcement Learning/agent-workspace/explainer-course")
IMG, CLIP, MY = X + "/img/", X + "/clips/", D + "/img/"
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "/mario-rl-talk.pptx"  # .pptx embeds videos: keep it off git

INK, PAPER, PAPER2 = "14213D", "FBFBF8", "EEF1F6"
BODY, ACCENT, ACCENT_HI, SOFT, LINE = "4A5568", "C2410C", "F08A4B", "BFCCE0", "D5DBE5"
GRAY, SLATE, BLUE, EMPTY, CARD_DK = "9AA5B8", "5B6577", "2563A8", "E3E8F0", "1F2E52"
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
    return s

def text(s, x, y, w, h, runs, size=32, color=BODY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts})."""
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

def box(s, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None, line=None, name=None):
    r = s.shapes.add_shape(shape, px(x), px(y), px(w), px(h))
    r.fill.solid(); r.fill.fore_color.rgb = rgb(fill); r.shadow.inherit = False
    if line: r.line.color.rgb = rgb(line); r.line.width = Pt(1.5)
    else: r.line.fill.background()
    if radius is not None: r.adjustments[0] = radius
    if name: r.name = name
    return r

def label_box(s, x, y, w, h, fill, t, size=32, color=PAPER, bold=True, radius=0.18, line=None):
    r = box(s, x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE, radius, line)
    tf = r.text_frame; tf.margin_left = tf.margin_right = px(16); tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, para in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        for tt, o in ([(para, {})] if isinstance(para, str) else para):
            rr = p.add_run(); rr.text = tt; f = rr.font; f.name = FONT
            f.size = Pt(o.get("size", size) / 2); f.bold = o.get("bold", bold); f.color.rgb = rgb(o.get("color", color))
    return r

def arrow(s, x1, y1, x2, y2, color=INK, width=2.5, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(width)
    if dash: c.line.dash_style = 4
    ln = c.line._get_or_add_ln(); tail = OxmlElement("a:tailEnd"); tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med"); ln.append(tail)
    return c

def vline(s, x, y1, y2, color=INK, width=1.5, dash=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x), px(y1), px(x), px(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(width)
    if dash: c.line.dash_style = 4
    return c

def header(s, eyebrow, title, dark=False):
    text(s, 128, 112, 1664, 30, eyebrow.upper(), size=24, bold=True, color=ACCENT_HI if dark else ACCENT)
    text(s, 128, 156, 1664, 100, title, size=72, bold=True, color=PAPER if dark else INK)

def footer(s, t, dark=False):
    text(s, 128, 990, 1664, 34, t, size=24, color=SOFT if dark else BODY, name="Source")

def picture(s, path, x, y, w, h, alt):
    p = s.shapes.add_picture(path, px(x), px(y), px(w), px(h)); p._element.nvPicPr.cNvPr.set("descr", alt); return p

def movie(s, clip, poster, x, y, w, h, alt):
    m = s.shapes.add_movie(clip, px(x), px(y), px(w), px(h), poster_frame_image=poster, mime_type="video/mp4")
    m._element.nvPicPr.cNvPr.set("descr", alt); return m

def ladder(s, rows, y0, rowh, scale=0.42, x_lab=128, x_bar=820, rnd=845):
    """rows: (change, why, before_label, before, after_label, after). Paired bars on one x scale."""
    for i, (chg, why, bl, b, al, a) in enumerate(rows):
        y = y0 + i * rowh
        text(s, x_lab, y + 2, 650, 50, chg, size=32, bold=True, color=INK)
        text(s, x_lab, y + 50, 650, 90, why, size=24)
        for k, (lab, v, col) in enumerate([(bl, b, GRAY), (al, a, ACCENT)]):
            yy = y + 8 + k * 58
            box(s, x_bar, yy, v * scale, 46, col)
            text(s, x_bar + v * scale + 14, yy + 4, 260, 40, f"{v:,}", size=32, bold=(k == 1), color=ACCENT if k else INK)
            text(s, x_bar + 14, yy + 9, v * scale - 20, 30, lab, size=24, color=INK if k == 0 else PAPER)

# 1 cover --------------------------------------------------------------------
s = slide(INK, "30 seconds. “We taught an agent to play Super Mario from the screen. First the RL story on level 1-1: what we changed and why. Then our innovation: we changed what the agent sees, and let a language model write the network.”")
text(s, 128, 128, 1664, 30, "INTRODUCTION TO REINFORCEMENT LEARNING · UNIVERSITY OF HAIFA", size=24, bold=True, color=ACCENT_HI)
text(s, 128, 190, 1500, 420, "Teaching an agent to play Mario, then changing what it sees", size=120, bold=True, color=PAPER)
text(s, 128, 800, 1600, 60, "Baruh · Michelle · Alon · Ori", size=44, color=PAPER)
text(s, 128, 872, 1600, 50, "Prof. Teddy Lazebnik · [talk date]", size=32, color=SOFT)

# 2 MDP loop -----------------------------------------------------------------
s = slide(PAPER, "1 minute. Walk the loop with your hand. State: the last 4 gray screens, because one picture does not show speed. The agent is a neural network that picks one of 2 buttons. The game is deterministic: same state and button, same result. Reward: progress to the right, minus time, minus dying. Point at the clip: “This is random play. It reaches 845 on average. On 1-1, every score today is compared with 845.” The flag is about 3,100 pixels away.")
header(s, "The RL problem", "Mario as a loop: see, act, get rewarded")
for i in range(4):
    picture(s, MY + f"s{i+1}.png", 128 + i * 34, 330 + i * 34, 230, 230, f"Gray game screen {i+1} of 4")
text(s, 128, 650, 400, 80, [[("State s", {"bold": True, "color": INK})], "last 4 screens, gray, 84 × 84"], size=24)
label_box(s, 660, 390, 340, 150, INK, [[("Agent", {"size": 44})], [("a neural network", {"size": 24, "bold": False, "color": SOFT})]])
arrow(s, 500, 465, 650, 465)
text(s, 1180, 330, 520, 34, [[("Action a", {"bold": True, "color": INK}), (" · 2 buttons", {})]], size=24)
label_box(s, 1180, 376, 300, 60, PAPER2, "run right", size=32, color=INK, line=LINE)
label_box(s, 1180, 452, 300, 60, PAPER2, "run right + jump", size=28, color=INK, line=LINE)
arrow(s, 1010, 465, 1170, 465)
movie(s, CLIP + "random.mp4", IMG + "p_random.jpg", 1500, 560, 292, 274, "Random play on level 1-1: Mario runs and dies early")
text(s, 1500, 846, 292, 70, [[("Random play: ", {}), ("845", {"bold": True, "color": ACCENT})], "our zero line on 1-1"], size=24)
arrow(s, 1330, 522, 1490, 620)
text(s, 1500, 400, 292, 120, [[("Game", {"bold": True, "color": INK})], "deterministic: same state + button → same next screen"], size=24)
arrow(s, 1490, 700, 545, 700)
label_box(s, 640, 730, 700, 110, "FBE9DF", [[("Reward r", {"bold": True, "color": ACCENT})], [("progress right − time − dying", {"bold": False, "color": INK})]], size=32, radius=0.2)

# 3 two algorithms ------------------------------------------------------------
s = slide(PAPER2, "1 minute. Both read the same 4 screens with the same network body. DDQN, value-based: it estimates how good each button is, and presses the best. It learns again from old games in a replay memory, and one network chooses while a second one scores, which stops it from overestimating. PPO, policy-gradient: it outputs how likely each button is and samples. It learns only from fresh games, 8 at a time, and clips each update so the policy changes a little at a time. The numbers on the slide are an illustration.")
header(s, "Two algorithms from the course", "Learn values, or learn the policy")
for row, (name, kind, outs, pick, notes) in enumerate([
        ("Double DQN", "value-based", [("value of right", 0.55, "12.3"), ("value of right + jump", 0.75, "14.1")], "press the higher value", ["replays old games from memory", "one network picks, a second scores: less overestimation"]),
        ("PPO", "policy gradient", [("P(right)", 0.30, "30%"), ("P(right + jump)", 0.70, "70%")], "sample a button", ["8 games at once, fresh data only", "clipped updates: small steps"])]):
    y = 300 + row * 340
    box(s, 128, y, 1664, 310, PAPER, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    text(s, 168, y + 32, 360, 60, name, size=44, bold=True, color=INK)
    text(s, 168, y + 92, 360, 40, kind, size=24, color=ACCENT, bold=True)
    for k, n in enumerate(notes):
        text(s, 168, y + 150 + k * 66, 400, 70, n, size=24)
    picture(s, MY + "s4.png", 600, y + 70, 150, 150, "Four gray screens")
    arrow(s, 760, y + 145, 820, y + 145)
    label_box(s, 830, y + 100, 160, 90, INK, "network", size=28)
    arrow(s, 1000, y + 145, 1060, y + 145)
    for k, (lab, v, val) in enumerate(outs):
        yy = y + 70 + k * 90
        text(s, 1070, yy, 330, 30, lab, size=24, color=INK)
        box(s, 1070, yy + 34, v * 300, 34, ACCENT if k == 1 else GRAY)
        text(s, 1070 + v * 300 + 12, yy + 34, 120, 34, val, size=28, bold=True, color=INK)
    arrow(s, 1520, y + 145, 1580, y + 145)
    text(s, 1590, y + 110, 180, 80, pick, size=28, bold=True, color=INK)

# 4 DDQN ladder --------------------------------------------------------------
s = slide(PAPER, "1 minute. Each row changes one thing, on 1-1, and says why in RL terms. Exploration: the tutorial’s epsilon decays so slowly that it is still 0.78 after 1M steps, so the agent stays mostly random and rarely uses what it learned. Ours falls from 1 to 0.05 in the first 100k steps, then it exploits. Discount: gamma 0.9 instead of 0.99. Mario only needs to plan the next few jumps, and a shorter horizon gives steadier targets. Three-step returns: the reward moves back three steps per update instead of one, so it reaches the jump that earned it sooner. Dueling alone stayed within the noise. The third row is compared with a rerun of the same settings on the newer code, 849. Final networks of this agent score 1,471 over 30 games; that is the number on the later slides.")
header(s, "Making Double DQN learn · level 1-1", "Each change, and why it helps")
ladder(s, [
    ("Stop exploring sooner", "tutorial ε is still 0.78 after 1M steps (mostly random); ours reaches 0.05 by 100k, then uses what it learned", "tutorial schedule", 658, "ours", 1176),
    ("Plan a shorter horizon", "γ 0.9 instead of 0.99: Mario needs the next few jumps, and nearer targets are steadier", "γ = 0.99", 753, "γ = 0.9", 1176),
    ("Pass reward back faster", "3-step returns (+ dueling): the reward moves back 3 steps per update, not 1", "1-step", 849, "3-step + dueling", 1771)],
    y0=320, rowh=200)
footer(s, "Training score on 1-1 (random play = 845): mean of the last 3 evaluations, 3 seeds, 1M steps. Dueling alone: within the noise (940).")

# 5 PPO ladder ---------------------------------------------------------------
s = slide(PAPER2, "1 minute. PPO started badly. With the large raw reward, the updates were so large that every seed collapsed into pressing one button: its entropy fell to zero. Dividing the reward by 15 stopped the collapse; the score gain itself is within the noise. Normalising the reward while it learns works much better: it likely keeps the value targets on a steady scale, and every seed beat DDQN. Then gamma 0.9 instead of 0.99 helped PPO in all six settings we tried. In the same setting, minibatch 128, it goes from 950 to 1,922. That is the best of 12 settings, so 1,922 is optimistic.")
header(s, "Making PPO learn · level 1-1", "Each change, and why it helps")
ladder(s, [
    ("Shrink the reward", "raw reward: every seed collapsed into one button. ÷ 15 stops that; score gain within noise", "raw", 638, "÷ 15", 793),
    ("Normalise the reward", "a running scale likely keeps the value targets steady while it learns", "raw", 638, "normalised", 1863),
    ("Plan a shorter horizon", "same settings (minibatch 128), only γ changes: better in all 6 settings we tried", "γ = 0.99", 950, "γ = 0.9", 1922)],
    y0=320, rowh=200)
footer(s, "Training score on 1-1 (random play = 845): mean of the last 3 evaluations, 3 seeds, 1M steps. 1,922 is the best of 12 settings: optimistic.")

# 6 tie + new level ------------------------------------------------------------
s = slide(PAPER, "45 seconds. We retrained the best version of each on five fresh seeds: they tie. So which algorithm wins depends on the settings. Then play the two clips: the same agent on 1-1 and on 1-2. Every picture agent trained on 1-1 scores below random play on 1-2, which gets 648.")
header(s, "The gap", "Tuned, they tie. A new level breaks both")
text(s, 128, 300, 560, 34, "5 FRESH SEEDS · 1-1", size=24, bold=True)
for k, (lab, v, col) in enumerate([("Double DQN", 1775, SLATE), ("PPO", 1735, BLUE)]):
    h = v * 0.26
    box(s, 160 + k * 240, 860 - h, 180, h, col)
    text(s, 140 + k * 240, 860 - h - 50, 220, 44, f"{v:,}", size=44, bold=True, color=INK, align=PP_ALIGN.CENTER)
    text(s, 130 + k * 240, 876, 240, 34, lab, size=24, color=INK, align=PP_ALIGN.CENTER)
movie(s, CLIP + "ppo.mp4", IMG + "p_ppo.jpg", 760, 320, 500, 469, "A strong PPO agent on level 1-1, running far")
movie(s, CLIP + "ppo12.mp4", IMG + "p_ppo12.jpg", 1292, 320, 500, 469, "The same PPO agent on level 1-2, dying at the first enemies")
text(s, 760, 806, 500, 80, [[("Trained level 1-1: ", {}), ("1,912", {"bold": True, "color": INK})]], size=32)
text(s, 1292, 806, 500, 80, [[("New level 1-2: ", {}), ("412", {"bold": True, "color": ACCENT}), (" (random 648)", {})]], size=32)
footer(s, "Bars: training score (mean of last 3 evaluations), 5 fresh seeds. Clips and 1,912 / 412: final networks of the γ = 0.9 PPO (3 seeds), 30 games.")

# 7 black sky -> idea ---------------------------------------------------------
s = slide(PAPER2, "45 seconds. Same level, same enemies, only the sky is black: four of five agent groups fall to about random play or below. They learned much of what 1-1 looks like, not only what an enemy is. The exception, PPO with reward normalisation, still drops from 1,740 to 1,206. The game is deterministic, so from one exact state two buttons lead to at most two next states, but the agent must find that inside 28,224 pixels. So our idea: change the state, not the algorithm.")
header(s, "Why it fails", "It learned the look, partly")
picture(s, MY + "sky_normal.png", 128, 310, 400, 375, "Level 1-1 with its normal blue sky")
picture(s, MY + "sky_black.png", 552, 310, 400, 375, "The same moment of level 1-1 with a black sky")
text(s, 128, 696, 400, 34, "Level 1-1, as trained", size=24)
text(s, 552, 696, 400, 34, "Same level, black sky", size=24)
for i, (big, lbl) in enumerate([("1,122 → 546", "Double DQN on 1-1"), ("1,912 → 775", "PPO on 1-1")]):
    text(s, 1040, 320 + i * 170, 752, 90, big, size=72, bold=True, color=ACCENT)
    text(s, 1040, 405 + i * 170, 752, 40, lbl, size=32)
text(s, 1040, 660, 752, 60, "4 of 5 agent groups fell to about random play (845) or below", size=24)
box(s, 128, 790, 1664, 150, INK, MSO_SHAPE.ROUNDED_RECTANGLE, 0.12)
text(s, 176, 820, 1570, 100, [[("Our idea: ", {"color": ACCENT_HI}), ("change what the agent sees, not the algorithm", {"color": PAPER})]], size=44, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# 8 map ----------------------------------------------------------------------
s = slide(PAPER, "1.5 minutes. Our main innovation. Instead of pixels, the agent gets a 13 by 16 map of what is where: solid, enemy, Mario. It is closer to a true Markov state, and it looks the same in every level, whatever the colours. On 1-1, the same DDQN with the map instead of the picture goes from 1,471 to 2,264. On the 7 levels it never saw, PPO trained on the same 22 levels goes from 1.21 to 1.75 times random play, and every map run beat every picture run. The catch, said out loud: the map is read from the game’s memory. It shows what a good state is worth, not that pictures cannot get there.")
header(s, "Our innovation · 1", "Give the agent a map of objects")
picture(s, MY + "frame3x.png", 128, 300, 384, 360, "A frame of level 1-1: Mario, a Goomba, blocks and the ground")
grid = json.load(open(MY + "grid.json")); S = 24; gx, gy = 536, 324
box(s, gx, gy, 16 * S, 13 * S, EMPTY, name="Object map")
for r, row in enumerate(grid):
    for c, v in enumerate(row):
        if v: box(s, gx + c * S + 1, gy + r * S + 1, S - 2, S - 2, {1: SLATE, 2: ACCENT, 3: BLUE}[v])
arrow(s, 470, 480, 560, 480, color=PAPER, width=3)
text(s, 128, 680, 800, 80, [[("13 × 16 map from game memory: ", {}), ("solid", {"bold": True, "color": SLATE}), (" · ", {}), ("enemy", {"bold": True, "color": ACCENT}),
     (" · ", {}), ("Mario", {"bold": True, "color": BLUE}), (". Same look in every level.", {})]], size=24)
for j, (title, rows, fmt, scale) in enumerate([("ON 1-1 · DDQN, 1M STEPS", [("picture", 1471, GRAY), ("map", 2264, ACCENT)], "{:,}", 0.3),
                                             ("7 NEW LEVELS · PPO, 22 TRAINING LEVELS · × RANDOM PLAY", [("picture", 1.21, GRAY), ("map", 1.75, ACCENT)], "{:.2f} ×", 340)]):
    y = 310 + j * 330
    text(s, 1010, y, 780, 34, title, size=24, bold=True)
    for k, (lab, v, col) in enumerate(rows):
        yy = y + 50 + k * 90
        box(s, 1010, yy, v * scale, 70, col)
        text(s, 1026, yy + 18, 200, 34, lab, size=28, bold=True, color=INK if k == 0 else PAPER)
        text(s, 1010 + v * scale + 16, yy + 12, 380, 50, fmt.format(v), size=44 if j == 0 else 36, bold=True, color=ACCENT if k else INK)
footer(s, "1-1: final networks, 30 games, 3 seeds. New levels: levels split in advance (22 train, 7 test); ratio to random play with 7 buttons.")

# 9 planner ------------------------------------------------------------------
s = slide(PAPER2, "45 seconds. Model-based RL, from the Bellman lectures. No network: we group game states into cells, count which cell follows which button, and solve the table exactly with value iteration. In the real game a button leads to exactly one next state. Coarse cells hide so much that a button seems to lead to four places, and the plan is worse than random. Fine cells come close to one, and the plan finishes 1-1 in 57 of 90 games. It reads memory and memorises one level, so it measures the state, it does not compete with the pixel agents.")
header(s, "Our innovation · 2", "A good state makes the future predictable")
steps = [("states → cells", "position, speed, jump, nearest enemy"), ("count", "which cell follows which button"), ("value iteration", "solve the Bellman equation exactly")]
for i, (a, b) in enumerate(steps):
    x = 128 + i * 560
    label_box(s, x, 300, 480, 130, INK, [[(a, {"size": 36})], [(b, {"size": 24, "bold": False, "color": SOFT})]], radius=0.15)
    if i < 2: arrow(s, x + 488, 365, x + 552, 365)
text(s, 128, 480, 1664, 34, "SCORE ON 1-1 BY CELL SIZE · FEWER POSSIBLE NEXT CELLS → BETTER PLAN", size=24, bold=True)
for k, (lab, nxt, v, col) in enumerate([("coarse", "≈ 4 next cells", 485, GRAY), ("medium", "2.9 – 3.0", 2349, SLATE), ("fine", "2.3 – 2.4", 2606, ACCENT)]):
    y = 530 + k * 120
    text(s, 128, y + 12, 200, 40, lab, size=32, bold=True, color=INK)
    text(s, 128, y + 56, 340, 30, nxt + (" · flag in 57 of 90" if k == 2 else (" · below random" if k == 0 else "")), size=24, color=ACCENT if k == 2 else BODY, bold=(k == 2))
    box(s, 480, y, v * 0.44, 84, col)
    text(s, 480 + v * 0.44 + 16, y + 18, 200, 50, f"{v:,}", size=36, bold=True, color=ACCENT if k == 2 else INK)
vline(s, 480 + 845 * 0.44, 520, 900)
text(s, 480 + 845 * 0.44 - 120, 908, 240, 30, "random = 845", size=24, align=PP_ALIGN.CENTER)
footer(s, "Cells read from game memory; built from 1M steps of play. It memorises 1-1, so it is not a race against the pixel agents.")

# 10 LLM repair ----------------------------------------------------------------
E = json.load(open(MY + "edits.json"))
s = slide(PAPER, "45 seconds. A language model got our trained DDQN’s weights and a scoring tool. No training, no gradients: it edits weights by hand. Every attempt improved 1-1, by 131 to 429. The control matters: 420 random edits that change as many of the network’s decisions. They gain about nothing on average, minus 8. The model’s 7 edits, Fable and Opus together, beat 418 of the 420; both misses are Opus controls. So it matters which decisions change. Limits: one starting network, one level; it did not help on 1-2.")
header(s, "Our innovation · 3", "A language model repairs our network by hand")
text(s, 128, 290, 1664, 50, "Our trained DDQN on 1-1: 1,105. Claude edits its weights. No training, no gradients.", size=32)
x0, x1, lo, hi = 470, 1792, -760, 460
sx = lambda g: x0 + (g - lo) / (hi - lo) * (x1 - x0)
rnd = random.Random(7)
for g in E["random"]:
    box(s, sx(g) - 6, 470 + rnd.random() * 150 - 6, 12, 12, GRAY, MSO_SHAPE.OVAL)
for att, g in E["agent"]:
    box(s, sx(g) - 15, 720 - 15, 30, 30, ACCENT if att.startswith(("fable", "pilot")) else BLUE, MSO_SHAPE.OVAL, line=PAPER)
box(s, x0, 800, x1 - x0, 2, INK)
for g in (-600, -300, 0, 300):
    box(s, sx(g) - 1, 796, 2, 10, INK)
    text(s, sx(g) - 80, 814, 160, 30, f"{g:+,}" if g else "0", size=24, align=PP_ALIGN.CENTER)
vline(s, sx(0), 440, 790, color=BODY)
text(s, x0, 858, 1564, 34, "change in score on 1-1 after the edit", size=24, align=PP_ALIGN.CENTER)
text(s, 128, 520, 300, 80, [[("420 random edits", {"bold": True, "color": INK})], "average −8"], size=24)
text(s, 128, 690, 300, 80, [[("7 by the model", {"bold": True, "color": ACCENT})], "+131 to +429"], size=24)
text(s, 1100, 360, 692, 60, [[("Fable 5.2: 1,105 → ", {}), ("1,433", {"bold": True, "color": ACCENT}), (" (mean of 3)", {})]], size=32)
text(s, 1100, 400, 692, 60, [[("the 7 model edits beat ", {}), ("418 of 420", {"bold": True, "color": ACCENT}), (" equal-size random edits", {})]], size=24)
footer(s, "Orange: Fable 5.2 (3 attempts + pilot); blue: Opus 5.5 (3). Same network, same 30 games. Idea: Takehi et al. 2026 (MIT). Did not help on 1-2.")

# 11 written from zero -------------------------------------------------------
s = slide(PAPER2, "45 seconds. Talk over the clip. Every weight starts at zero, and the model writes them by hand, as readable rules such as “pit edge ahead: jump”. The network reads the map. With our 2 buttons, Fable’s networks reach 2,765 on 1-1 and the flag in 65 of 90 games. All eight finished attempts beat the bar we fixed in advance, our own three-rule network: 1,891 with 2 buttons, 1,807 with 12. With 12 buttons, Opus takes the warp pipe: 3,030 on 1-1. Say the limit honestly: the model knows Mario from its own training, and Opus knew 1-1 from its training, one session named the warp pipe before playing, and on new levels it scores 511, below the three-rule network’s 728.")
header(s, "Our innovation · 3", "It can even write a network from zero")
movie(s, CLIP + "b12warp.mp4", IMG + "p_b12warp.jpg", 1132, 300, 660, 619, "A network written by Opus takes the warp pipe on level 1-1 and reaches the flag")
text(s, 128, 300, 960, 100, "All weights start at 0. The model writes rules into them, such as “pit edge ahead: jump”. The network reads the map.", size=32)
for i, (big, lbl) in enumerate([("2,765", "on 1-1 · Fable 5.2, 2 buttons, mean of 3"), ("65 of 90", "games reach the flag"), ("3,030", "on 1-1 · Opus 5.5, 12 buttons, takes the warp pipe")]):
    text(s, 128, 440 + i * 160, 960, 90, big, size=72, bold=True, color=ACCENT if i < 2 else BLUE)
    text(s, 128, 522 + i * 160, 960, 40, lbl, size=24)
footer(s, "Bar fixed in advance: our three-rule network, 1,891 (2 buttons) / 1,807 (12). Caveat: Opus knew 1-1 from training; new levels 511, below the rules’ 728.")

# 12 everything on 1-1 -------------------------------------------------------
s = slide(INK, "1 minute. Everything on one chart: final networks on 1-1, 30 test games each. Gray is random play. Blue is the RL work: from the first settings to tuned DDQN and PPO. Orange is our innovation: the map, the exact planner, and networks repaired or written by a language model, up to the warp pipe near the flag. Three take-aways: the choice of algorithm mattered least: settings moved 1-1 most, and the state is what helped on new levels; a lead must survive fresh seeds; and the limits: few seeds, the map and planner read memory, and the language model already knows Mario. Next: learn the map from pixels. Then questions.")
header(s, "Everything on level 1-1", "From random play to the flag", dark=True)
bars = [("Random play", 845, GRAY), ("PPO, first settings", 754, SOFT), ("DDQN, first settings", 1122, SOFT), ("DDQN, 3-step + dueling", 1471, SOFT),
        ("PPO, normalised reward", 1740, SOFT), ("PPO, γ = 0.9", 1912, SOFT), ("DDQN repaired by hand (from 1,105)", 1433, ACCENT_HI),
        ("DDQN reading the map", 2264, ACCENT_HI), ("Exact planner, fine cells", 2606, ACCENT_HI), ("Written from zero, 2 buttons", 2765, ACCENT_HI),
        ("Written from zero, 12 buttons", 3030, ACCENT_HI)]
bx, sc = 600, 0.36
for i, (lab, v, col) in enumerate(bars):
    y = 290 + i * 62 + (14 if i >= 6 else 0)
    text(s, 100, y + 7, 480, 34, lab, size=24, color=PAPER, align=PP_ALIGN.RIGHT)
    box(s, bx, y, v * sc, 46, col)
    text(s, bx + v * sc - 132, y + 5, 120, 40, f"{v:,}", size=28, bold=True, color=INK, align=PP_ALIGN.RIGHT)
vline(s, bx + 3100 * sc, 280, 990, color=ACCENT_HI)
text(s, bx + 3100 * sc - 150, 240, 300, 34, "flag ≈ 3,100", size=24, bold=True, color=ACCENT_HI, align=PP_ALIGN.CENTER)
text(s, 1500, 112, 292, 80, [[("■ ", {"color": SOFT}), ("RL tuning", {})], [("■ ", {"color": ACCENT_HI}), ("our innovation", {})]], size=24, color=PAPER)
footer(s, "Final networks, 30 games on 1-1 with random starts and 5% random presses. Map, planner and written networks read game memory.", dark=True)

prs.core_properties.title = "Mario-RL: 10-minute talk"
prs.save(OUT)
print(OUT, len(prs.slides))
