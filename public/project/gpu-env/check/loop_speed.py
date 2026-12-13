exec(open("check/equivalence2.py").read().split("def nesle(seq)")[0])
import torch, torch.nn.functional as Fn, time, sys
sys.path.insert(0, r"A:/courses/reinforcement learning/project/Mario-RL-levels/public/project/src")
from baseline_ddqn.net import build_cnn
dev = torch.device("cuda"); net = build_cnn(4, 7).to(dev)
for n in (256, 1024):
    b = CudaBatch(n, 4, ROM, STATE); b.reset()
    stack = torch.zeros((n, 4, 84, 84), device=dev)
    w = torch.tensor([0.299, 0.587, 0.114], device=dev)
    def step(acts, render=True):
        b.step(acts, render_frame=render, copy_obs=False)
        if render:
            b.render_device()
            fr = torch.utils.dlpack.from_dlpack(b.frames_device())
            return fr
    acts = np.full(n, 0x80, np.uint8); fr = step(acts); print("frames tensor", tuple(fr.shape), fr.dtype, fr.device)
    for mode in ("game only", "game+draw", "full loop"):
        torch.cuda.synchronize(); t = time.perf_counter(); k = 40
        for _ in range(k):
            if mode == "game only": step(acts, render=False); continue
            fr = step(acts)
            if mode == "full loop":
                x = fr[..., :3].float() if fr.shape[-1] in (3, 4) else fr.float()
                g = (x * w).sum(-1)[:, None]
                g = Fn.interpolate(g, size=(84, 84), mode="area")
                stack = torch.cat([stack[:, 1:], g], 1)
                with torch.no_grad(): a = net(stack / 255).argmax(1)
                acts = np.where(a.cpu().numpy() % 2 == 0, 0x80, 0x81).astype(np.uint8)
        torch.cuda.synchronize(); print(f"{n} games, {mode}: {n*k/(time.perf_counter()-t):,.0f} steps/s")
    del b; torch.cuda.empty_cache()
