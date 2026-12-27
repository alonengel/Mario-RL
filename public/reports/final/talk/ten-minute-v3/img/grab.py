import sys, json, numpy as np
sys.path.insert(0, r"A:/mario-rl/Mario-RL-results2/public/project/src")
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from object_grid.grid import read_grid
from PIL import Image
out = sys.argv[1]
env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
env = JoypadSpace(env, [["right"], ["right","A"]])
env.reset()
for t in range(150):
    res = env.step(0 if t % 12 < 8 else 1); info = res[-1]
ram = env.unwrapped.ram
g = read_grid(np.array(ram))
Image.fromarray(env.unwrapped.screen.copy()).save(out + "/frame.png")
json.dump(g.tolist(), open(out + "/grid.json", "w"))
print(info["x_pos"]); print("\n".join("".join(".#EM"[v] for v in row) for row in g))
