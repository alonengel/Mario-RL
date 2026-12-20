"""Score published, already trained Mario agents with our test. Only their weights are loaded (weights_only=True).

viet      vietnh1009/Super-mario-bros-PPO-pytorch (MIT): one PPO network per level, 7 buttons. Preprocessing re-implemented from src/env.py.
tutorial  yfeng997/MadMario trained_mario.chkpt: the PyTorch tutorial authors' Double DQN, 2 buttons, level 1-1.
random7   random play with the 7 buttons.
Two conditions: "ours" = 30 episodes, seed 1000, eps 0.05, mixed start 0-30; "clean" = 1 episode with no randomness (deterministic).
"""
import os, sys, csv, multiprocessing as mp
P = "A:/courses/reinforcement learning/project"
sys.path.insert(0, P + "/Mario-RL-levels/public/project/src")
W = P + "/researchers"
OUT = P + "/runs/stage-8-levels/researchers/episodes.csv"
S7 = [["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["A"], ["left"]]

def work(job):
    kind, model, level, cond = job
    os.environ["MARIO_ACTIONS"] = "right2" if kind == "tutorial" else "simple7"
    import numpy as np, torch, cv2, gymnasium as gym, gym_super_mario_bros
    import torch.nn as nn, torch.nn.functional as F
    from nes_py.wrappers import JoypadSpace
    torch.set_num_threads(1); cv2.setNumThreads(1)
    from mario_common.evaluate import evaluate
    kw = dict(episodes=30, seed=1000) if cond == "ours" else dict(episodes=1, seed=1000, eps=0.0, random_start_max=0)
    if kind == "tutorial":
        ck = torch.load(f"{W}/tutorial/trained_mario.chkpt", map_location="cpu", weights_only=True)
        sd = ck["model"] if "model" in ck else ck
        sd = {k[len("online."):]: v for k, v in sd.items() if k.startswith("online.")}
        net = nn.Sequential(nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 1),
                            nn.ReLU(), nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, sd["9.weight"].shape[0]))
        net.load_state_dict(sd)
        @torch.no_grad()
        def pol(o): return int(net(torch.as_tensor(np.asarray(o), dtype=torch.float32)[None] / 255).argmax())
        mk = None
    else:
        class V(gym.Wrapper):   # his frames: gray, 84x84, max of the last 2 of 4 frames, stack of 4
            def __init__(s, e): super().__init__(e); s.st = None
            def g(s, f): return cv2.resize(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY), (84, 84)) / 255.0
            def reset(s, **k): o, i = s.env.reset(**k); s.st = np.stack([s.g(o)] * 4).astype(np.float32); return s.st, i
            def step(s, a):
                tot, last = 0.0, []
                for n in range(4):
                    o, r, te, tr, i = s.env.step(a); tot += float(r)
                    if n >= 2: last.append(s.g(o))
                    if te or tr: return s.st, tot, te, tr, i
                s.st = np.concatenate([s.st[1:], np.maximum(*last)[None]]).astype(np.float32); return s.st, tot, te, tr, i
        mk = lambda: V(JoypadSpace(gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0"), S7))
        if kind == "random7":
            rg = np.random.default_rng(0); pol = lambda o: int(rg.integers(7))
        else:
            sd = torch.load(f"{W}/viet/{model}.pt", map_location="cpu", weights_only=True)
            na = sd["actor_linear.weight"].shape[0]
            if na != 7: return [dict(kind=kind, model=model, level=level, cond=cond, episode=-1, max_x=-1, flag=-1, length=na, end="other action set")]
            @torch.no_grad()
            def pol(o):
                x = torch.from_numpy(np.asarray(o))[None]
                for c in ("conv1", "conv2", "conv3", "conv4"): x = F.relu(F.conv2d(x, sd[c + ".weight"], sd[c + ".bias"], stride=2, padding=1))
                x = F.linear(x.flatten(1), sd["linear.weight"], sd["linear.bias"])
                return int(F.linear(x, sd["actor_linear.weight"], sd["actor_linear.bias"]).argmax())
    r = evaluate(pol, make_env_fn=mk, level=level, **kw)
    return [dict(kind=kind, model=model, level=level, cond=cond, episode=x["episode"], max_x=x["max_x"], flag=x["flag_get"], length=x["length"], end=x["end_reason"]) for x in r["rows"]]

if __name__ == "__main__":
    lv = sorted(f[:-3] for f in os.listdir(W + "/viet"))
    J = [("tutorial", "tutorial", l, c) for l in ("1-1", "1-2") for c in ("clean", "ours")]
    J += [("viet", "1_1", "1-1", c) for c in ("clean", "ours")] + [("viet", "1_1", "1-2", "ours")]
    J += [("viet", m, m.replace("_", "-"), c) for m in lv if m != "1_1" for c in ("clean", "ours")]
    J += [("viet", "1_1", l, "ours") for l in ("2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1")]
    J += [("random7", "random7", m.replace("_", "-"), "ours") for m in lv]
    with mp.Pool(4, maxtasksperchild=8) as p, open(OUT, "w", newline="") as f:
        w = None
        for rows in p.imap(work, J):
            if w is None: w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
            w.writerows(rows); f.flush()
            x = [r["max_x"] for r in rows]; print(rows[0]["kind"], rows[0]["model"], rows[0]["level"], rows[0]["cond"], "n", len(x), "mean", round(sum(x) / len(x), 1), "flags", sum(r["flag"] for r in rows), rows[0]["end"], flush=True)
