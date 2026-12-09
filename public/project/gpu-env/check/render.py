exec(open("check/equivalence2.py").read().split("rng = np.random.default_rng(1)")[0])
import cv2
rng = np.random.default_rng(5); seq = np.where(rng.random(120) < .6, 0x80, 0x81).astype(np.uint8)
e = gym_super_mario_bros.make("SuperMarioBros-1-1-v0"); e.reset(seed=0)
b = CudaBatch(1, 4, ROM, STATE); b.reset()
for a in np.nonzero(b.ram()[0] != R0)[0]: b.poke_ram(int(a), int(R0[a]))
rows = []
for t, a in enumerate(seq, 1):
    for _ in range(4): o, *_ = e.step(int(a))
    b.step(np.array([a], np.uint8), render_frame=True, copy_obs=True)
    if t in (1, 5, 20, 40, 80, 120):
        g = np.asarray(b.render())[0]; o = np.asarray(o)
        if g.shape != o.shape: print("shapes", g.shape, o.shape); g = g[..., :3]
        d = np.abs(g.astype(int) - o.astype(int)).sum(-1) > 0
        gray = lambda im: cv2.resize(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2GRAY), (84, 84), interpolation=cv2.INTER_AREA)
        dg = np.abs(gray(g).astype(int) - gray(o).astype(int))
        print(f"step {t}: differing screen pixels {d.mean()*100:.2f}% (HUD rows 0-31: {d[:32].mean()*100:.1f}%, play area: {d[32:].mean()*100:.2f}%), 84x84 gray: max diff {dg.max()}, mean {dg.mean():.2f}")
        rows.append(np.hstack([o, g, (d[..., None] * 255).repeat(3, -1).astype(np.uint8)]))
cv2.imwrite("check/render_compare.png", cv2.cvtColor(np.vstack(rows[2:5]), cv2.COLOR_RGB2BGR)); e.close()
