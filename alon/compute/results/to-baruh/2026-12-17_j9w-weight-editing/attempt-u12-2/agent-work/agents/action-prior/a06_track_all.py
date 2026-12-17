"""Run the Mario row detector over the whole trace and cache results."""
import numpy as np
from common import *
from mario_pos import track

t = load_trace()
cam, out = track(t["picture"], t["x_before"], t["episode"])
np.savez(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz", cam=cam, top=out[:, 0], bot=out[:, 1],
         npix=out[:, 2], support=out[:, 3])
print("done; frames with no detection:", (out[:, 0] < 0).sum(), "of", len(out))
bot = out[:, 1]
print("bottom row histogram (top 15):", sorted(zip(*np.unique(bot, return_counts=True)), key=lambda z: -z[1])[:15])
