import sys

sys.path.insert(0, "work")
from edits import load, save, step1  # noqa: E402

save(step1(load()), "work/try1.npz")
print("saved work/try1.npz")
