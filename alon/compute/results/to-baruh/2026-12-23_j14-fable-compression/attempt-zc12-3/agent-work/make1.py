import sys, numpy as np
sys.path.insert(0, "work")
from route import *
S, C, X, EP = load_frames([0])
# camera intervals (my panorama coordinates; Mario's x is about S + 110 when he runs) where A is held
ZONES = [(142, 224),   # jump at x~252-264: over the first goomba, onto the brick row
         (274, 292),   # short hop off the brick row (x~384-400): fly over pipe 1
         (314, 342),   # at the foot of pipe 1 (if Mario came along the ground instead)
         (468, 490),   # at the foot of pipe 2: jump up its face
         (560, 622)]   # after dropping off pipe 2: jump over the second goomba and up pipe 3
S_END = 622
DITHER = dict(dims=[2, 7, 11, 13, 20, 24], tau=3.8, gain=0.1)
def design(S, C, EP):
    lms = make_landmarks(ZONES, S_END, S, C, EP)
    for l in lms:
        if (l["lo"], l["hi"]) >= (274, 0) and l["hi"] <= 292: l["boost"] = 1.5     # 18-px zone: 1.5 x vote
    return build(set_radii(lms), dither=DITHER, b4=0.05), lms
if __name__ == "__main__":
    w, lms = design(S, C, EP)
    print("landmarks", len(lms))
    check(w, ZONES, S_END, S, C, "all call-0 frames (in sample):")
    # leave-one-episode-out: landmarks from the other episodes, tested on the held-out one
    for e in (2, 12, 15, 22, 26, 29):
        w2, _ = design(S[EP != e], C[EP != e], EP[EP != e])
        act, want, q, h2 = check(w2, ZONES, S_END, S[EP == e], C[EP == e], verbose=False)
        bad = np.flatnonzero(act != want)
        print(f"held-out episode {e}: frames {len(act)} wrong {len(bad)} at S={np.round(S[EP == e][bad]).tolist()[:14]}")
    # the fallback unit on recorded codes: how often would it say "release"?
    a = np.abs(C[:, DITHER["dims"]])
    zig = (a - 2 * np.maximum(a - 1, 0) + 2 * np.maximum(a - 2, 0) - 2 * np.maximum(a - 3, 0)).sum(1)
    print("zig percentiles 10/25/50/75/90:", np.percentile(zig, [10, 25, 50, 75, 90]), " fraction above tau:", (zig > DITHER["tau"]).mean())
    np.savez("work/try1.npz", **w)
    # exact check through forward() on recorded pictures (4 stacked pictures of one episode)
    import torch
    sys.path.insert(0, "."); from mario_tool import forward
    t = load(0); m = np.flatnonzero(t["episode"] == 15)[40:60]
    pics = np.stack([t["picture"][i - 3:i + 1] for i in m])
    q, hid = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(pics))
    print("code from forward() equals recorded code:", float(np.abs(hid[:, :32].numpy() - t["hidden"][m, :32]).max()))
    q2, _ = mlp(w, t["hidden"][m, :32].astype(np.float64))
    print("actions forward():", q.argmax(1).tolist()); print("actions numpy   :", q2.argmax(1).tolist()); print("S:", np.round(S[m]).tolist())
