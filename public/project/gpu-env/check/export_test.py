exec(open("check/coldstart2.py").read().split("res = {}")[0])
import os
os.makedirs("states", exist_ok=True)
def make_state(lv):
    w, s = map(int, lv.split("-"))
    e = gym_super_mario_bros.make(f"SuperMarioBros-{lv}-v0"); e.reset(seed=0); area = int(e.unwrapped.ram[AREA]) + 1; e.close()
    b, n = boot(w, s, area); k = 0
    while not ready(b.ram()[0]) and k < 600:
        b.step(np.array([0], np.uint8), render_frame=False, copy_obs=False); b.poke_ram(0x7A0, 0); k += 1
    # nes-py idles after the start screen until the clock ticks once (press/release start)
    t0 = (lambda r: int(r[0x7F8]) * 100 + int(r[0x7F9]) * 10 + int(r[0x7FA]))(b.ram()[0]); last = t0
    while True:
        b.step(np.array([8], np.uint8), render_frame=False, copy_obs=False); b.step(np.array([0], np.uint8), render_frame=False, copy_obs=False)
        tn = (lambda r: int(r[0x7F8]) * 100 + int(r[0x7F9]) * 10 + int(r[0x7FA]))(b.ram()[0])
        if tn < last: break
        last = tn
    data = bytes(b.export_fcs(0)); open(f"states/{lv}.fcs", "wb").write(data); return data
def compare(lv, data, steps=400, seed=3):
    e = gym_super_mario_bros.make(f"SuperMarioBros-{lv}-v0"); e.reset(seed=0); R = np.array(e.unwrapped.ram, np.uint8)
    b = CudaBatch(1, 4, ROM, data); b.reset(); G = b.ram()[0]
    nd = int((G != R).sum()); rng = np.random.default_rng(seed); seq = rng.choice(np.array([0x80, 0x81, 0x82, 0x83, 0x00, 0x01, 0x40], np.uint8), steps)
    bad, t = None, 0
    for t, a in enumerate(seq, 1):
        for _ in range(4):
            _, _, te, tr, _ = e.step(int(a))
            if te or tr: break
        b.step(np.array([a], np.uint8), render_frame=False, copy_obs=False)
        if te or tr: break
        P, Q = e.unwrapped.ram, b.ram()[0]
        if any(F[k](P) != F[k](Q) for k in F if k not in ("frame",)): bad = (t, {k: (F[k](P), F[k](Q)) for k in F if F[k](P) != F[k](Q)}); break
    e.close(); return nd, t, bad
for lv in ("1-1", "1-2", "2-2", "4-2", "8-3", "3-4", "6-4", "7-1"):
    d = make_state(lv); nd, t, bad = compare(lv, d)
    print(f"{lv}: state {len(d)} bytes; RAM bytes differing at start {nd}; played {t} steps; first gameplay difference: {bad}")
