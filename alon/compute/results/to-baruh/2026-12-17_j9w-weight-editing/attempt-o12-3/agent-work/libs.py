import importlib.util
for m in ['PIL', 'matplotlib', 'cv2', 'torch', 'scipy', 'imageio']:
    print(m, bool(importlib.util.find_spec(m)))
