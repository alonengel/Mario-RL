"""Hand-designed stimuli -> what the protected conv layers output for them.

A stimulus is a (4, 13, 16) map: plain level (ground in rows 11-12) plus Mario at a chosen cell in each frame.
template(move) = conv features of "Mario moved" minus conv features of "Mario stayed": the features that
carry the movement. No data is fitted here: the stimuli are designed, the conv layers are just evaluated.
"""
import numpy as np

from conv import conv_feats


def scene(mario_rows, col, cols=None, ground=True):
    """mario_rows: Mario's row in frames 0..3 (None = not on screen). col: his column (same in all frames
    unless cols gives one per frame)."""
    m = np.zeros((4, 13, 16), np.uint8)
    if ground:
        m[:, 11:, :] = 1
    for f, r in enumerate(mario_rows):
        if r is None or not 0 <= r <= 12:
            continue
        c = col if cols is None else cols[f]
        m[f, r, c] = 3
    return m


def feats(w, scenes):
    return conv_feats(w, np.stack(scenes)).reshape(len(scenes), -1)


def move_template(w, r, c, d, histories=((0, 0), (1, 1), (1, 2))):
    """Features of 'Mario is now at (r, c) and was at row r - d one decision ago' minus 'was at row r'.
    d = +1: he moved DOWN one row (falling), d = -1: he moved UP (rising).
    histories: (a, b) -> in frames 1 and 0 he was a and b rows further back along the same direction.
    Returns (template, mean features of the 'stayed' stimuli)."""
    moved, stayed = [], []
    for a, b in histories:
        moved.append(scene([r - d * (1 + b), r - d * (1 + a), r - d, r], c))
        stayed.append(scene([r - d * b, r - d * a, r, r], c))
    fm, fs = feats(w, moved), feats(w, stayed)
    return (fm - fs).mean(0), fs.mean(0), fm.mean(0)
