"""Does NeSLE's CUDA console play 1-1 exactly like nes-py (gym-super-mario-bros 9.1.0)?
Same button bytes, held 4 frames per step, from each one's start of 1-1. Compares RAM fields per step."""
import gzip, time, sys, numpy as np, gym_super_mario_bros, os
from nesle._cuda_core import CudaBatch
ROMF = os.path.join(os.path.dirname(gym_super_mario_bros.__file__), "_roms", "super-mario-bros.nes")
ROM = open(ROMF, "rb").read()
STATE = gzip.decompress(open("NeSLE/docs/data/smb_level1_1.state", "rb").read())
F = {"x": lambda r: int(r[0x6D]) * 256 + int(r[0x86]), "y": lambda r: int(r[0xCE]), "xspd": lambda r: int(r[0x57]),
     "state": lambda r: int(r[0x0E]), "timer": lambda r: int(r[0x7F8]) * 100 + int(r[0x7F9]) * 10 + int(r[0x7FA]),
     "enemy_x": lambda r: tuple(int(r[0x6E + k]) * 256 + int(r[0x87 + k]) if r[0x0F + k] else -1 for k in range(5)),
     "frame": lambda r: int(r[0x09])}
rng = np.random.default_rng(0)
seqs = [np.full(600, 0x80, np.uint8), np.where(rng.random(600) < .5, 0x80, 0x81).astype(np.uint8),
        rng.choice(np.array([0x00, 0x80, 0x81, 0x82, 0x83, 0x01, 0x40], np.uint8), 600)]

def nespy(seq):
    e = gym_super_mario_bros.make("SuperMarioBros-1-1-v0"); e.reset(seed=0); out = [{k: f(e.unwrapped.ram) for k, f in F.items()}]
    for a in seq:
        for _ in range(4):
            _, _, te, tr, _ = e.step(int(a))
            if te or tr: break
        out.append({k: f(e.unwrapped.ram) for k, f in F.items()})
        if te or tr: break
    e.close(); return out

def nesle(seq):
    b = CudaBatch(1, 4, ROM, STATE); b.reset(); out = [{k: f(b.ram()[0]) for k, f in F.items()}]
    for a in seq:
        b.step(np.array([a], np.uint8), render_frame=False, copy_obs=False)
        out.append({k: f(b.ram()[0]) for k, f in F.items()})
    return out

for name, s in zip(("hold right", "right / right+jump", "7 random buttons"), seqs):
    p, g = nespy(s), nesle(s)
    print(f"== {name}: nes-py steps {len(p)-1}")
    print("  start nes-py:", p[0], "\n  start NeSLE :", g[0])
    n = min(len(p), len(g)); first = {}
    for k in F:
        d = next((i for i in range(n) if p[i][k] != g[i][k]), None); first[k] = d
    print("  first differing step per field:", first)
    for i in (1, 10, 50, 100, n - 1):
        if i < n: print(f"  step {i}: nes-py x={p[i]['x']} y={p[i]['y']} enemies={p[i]['enemy_x']} | NeSLE x={g[i]['x']} y={g[i]['y']} enemies={g[i]['enemy_x']}")
for n in (512, 2048):
    b = CudaBatch(n, 4, ROM, STATE); b.reset(); a = rng.choice(np.array([0x80, 0x81], np.uint8), n)
    for _ in range(5): b.step(a, render_frame=False, copy_obs=False)
    t = time.perf_counter(); k = 100
    for _ in range(k): b.step(rng.choice(np.array([0x80, 0x81, 0x00, 0x40], np.uint8), n), render_frame=False, copy_obs=False)
    print(f"speed: {n} games, random buttons, RAM only: {n*k/(time.perf_counter()-t):,.0f} steps/s"); del b
