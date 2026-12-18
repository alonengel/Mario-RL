import numpy as np, zlib, struct, json

def write_png(path, img):
    """img: uint8 (H,W) gray or (H,W,3) rgb"""
    img = np.asarray(img, dtype=np.uint8)
    if img.ndim == 2:
        ctype = 0; raw = img
    else:
        ctype = 2; raw = img.reshape(img.shape[0], -1)
    h, w = img.shape[:2]
    data = b"".join(b"\x00" + raw[i].tobytes() for i in range(h))
    def chunk(tag, d):
        c = struct.pack(">I", len(d)) + tag + d
        return c + struct.pack(">I", zlib.crc32(tag + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

FONT = {
 '0':["111","101","101","101","111"], '1':["010","110","010","010","111"], '2':["111","001","111","100","111"],
 '3':["111","001","111","001","111"], '4':["101","101","111","001","001"], '5':["111","100","111","001","111"],
 '6':["111","100","111","101","111"], '7':["111","001","001","001","001"], '8':["111","101","111","101","111"],
 '9':["111","101","111","001","111"], ' ':["000","000","000","000","000"], '-':["000","000","111","000","000"],
 '.':["000","000","000","000","010"], 'r':["000","110","100","100","100"], 'x':["000","101","010","101","000"],
 'a':["010","101","111","101","101"], 's':["011","100","010","001","110"], '*':["101","010","111","010","101"],
 'q':["111","101","111","001","001"], 'e':["111","100","110","100","111"], ':':["000","010","000","010","000"],
}
def text_img(s, scale=2):
    h = 5; w = 4*len(s)
    im = np.zeros((h, w), np.uint8)
    for i, ch in enumerate(s):
        g = FONT.get(ch, FONT[' '])
        for r in range(5):
            for c in range(3):
                if g[r][c] == '1': im[r, 4*i+c] = 255
    return np.kron(im, np.ones((scale, scale), np.uint8))

def montage(pics, labels=None, cols=8, scale=3, path=None):
    """pics: list of (84,84) uint8; labels: list of strings"""
    n = len(pics); rows = (n + cols - 1)//cols
    ph, pw = pics[0].shape[0]*scale, pics[0].shape[1]*scale
    lab_h = 14
    H = rows*(ph+lab_h+2); W = cols*(pw+2)
    out = np.full((H, W), 60, np.uint8)
    for i, p in enumerate(pics):
        r, c = divmod(i, cols)
        y0 = r*(ph+lab_h+2); x0 = c*(pw+2)
        out[y0+lab_h:y0+lab_h+ph, x0:x0+pw] = np.kron(p, np.ones((scale, scale), np.uint8))
        if labels:
            t = text_img(labels[i], 2)
            t = t[:, :pw]
            out[y0+2:y0+2+t.shape[0], x0:x0+t.shape[1]] = t
    if path: write_png(path, out)
    return out

class Trace:
    def __init__(self, call):
        call = f"{int(call):03d}"
        self.result = json.load(open(f"log/calls/{call}/result.json"))
        t = np.load(f"log/calls/{call}/trace.npz")
        self.ep, self.st, self.x, self.q, self.a, self.rnd = t["episode"], t["step"], t["x_before"], t["q"].astype(np.float32), t["action"], t["random"]
        self.h = t["hidden"].astype(np.float32); self.pic = t["picture"]
        self.n = len(self.ep)
        # index of first row per episode
        self.first = np.r_[0, np.flatnonzero(np.diff(self.ep)) + 1]
        self.last = np.r_[self.first[1:] - 1, self.n - 1]
        # rows where the 4-stack can be rebuilt exactly
        pos = np.arange(self.n) - self.first[self.ep]
        self.pos = pos
        self.full = pos >= 3
    def stack(self, i):
        """(4,84,84) uint8 stack for row i (requires self.full[i])"""
        return self.pic[i-3:i+1]
    def stacks(self, idx):
        idx = np.asarray(idx)
        return np.stack([self.pic[i-3:i+1] for i in idx])

def conv_feats(w, x_uint8):
    """(B,4,84,84) uint8 -> flattened conv features (B,3136) as torch tensor"""
    import torch, torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).float().div_(255.0)
    tw = {k: torch.from_numpy(v) for k, v in w.items() if k[0] in "024"}
    x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
    x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
    x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
    return x
