"""Stage 7, B1: the object-grid observation (--obs-type grid), read from the game's RAM instead of pixels.

    grid       read_grid(ram) -> (13, 16) uint8 of object classes; ObjectGridObservation (env wrapper)
    net        the grid network body shared by DDQN (baseline_ddqn.net.MarioNet) and PPO (net.GridCNN)
    overlay    draw the grid over RGB frames (visual check), and capture test fixtures
    selfcheck  python public/project/src/object_grid/selfcheck.py

Everything else (env, actions, frame skip, reward, evaluator) is the pixel runs'. This file imports
nothing, so the env side stays torch-free.
"""
