"""Check sprites and render example probe pictures."""
import sys
import numpy as np
from probe_lib import SPR, make_bg, paste, pit, ROOT
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png


def sym(v):
    if v == 137:
        return "."
    if 135 <= v <= 139:
        return " "
    if v > 170:
        return "#"
    if v >= 140:
        return "+"
    if v >= 100:
        return "o"
    return "@"


for k, (p, m) in SPR.items():
    print(k, p.shape, "mask px", int(m.sum()))
    for i in range(p.shape[0]):
        print("   " + "".join(sym(v) if m[i, j] else "_" for j, v in enumerate(p[i])))
bg = make_bg()
imgs = [bg,
        paste(bg, "mario_stand", 66, 37),
        paste(bg, "mario_jump", 45, 37),
        paste(paste(bg, "pipe4", 50, 42), "mario_stand", 66, 36),
        paste(bg, "goomba", 66, 50),
        pit(paste(bg, "mario_stand", 66, 30), 40),
        paste(bg, "mario_stand", 66, 0)]
write_png(ROOT / "work" / "img" / "conv-semantics_probes.png", tile([np.clip(i, 0, 255).astype(np.uint8) for i in imgs], 4), scale=3)
print("wrote probes png")
