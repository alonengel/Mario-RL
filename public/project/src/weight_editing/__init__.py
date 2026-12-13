"""Weight-space programming, arm C1: a language model edits the last layers of a trained pixel DDQN by hand.

All commands: public/project/scripts/weight_editing.py (it finds src by itself; CPU only).

1. build    --checkpoint FILE.pt --packet PACKET --manifest PRIVATE/manifest.json --python PYTHON
            PACKET is all the editing agent gets. The manifest (which network, checksums) stays with us.
            PACKET must be outside every git repository (A:/courses is one). Copy the network first.
2. the attempt: a fresh agent started inside PACKET, told only "read README.md and do the job". Not in this code.
            Start it as its own session in that folder (a subagent of a course workspace sees the course's files),
            with file access limited to it.
3. random   --manifest M --packet PACKET --out DIR --kind scattered|structured      (run both, one DIR each)
            the controls: one random edit per different network the agent scored, with the same number of changed
            weights and the same L2 size in every array; the best on seed 3000 is kept (see random_control.py)
4. final    --manifest M --out DIR (--base | --packet PACKET | --random DIR | --npz FILE)
            checkpoint_final.pt and its score on seed 1000, once per arm
5. selfcheck [--networks FILE.pt ...] [--only CHECK ...]      (see selfcheck.py)

Selection is the same for the agent and for the control: the best seed-3000 score among the edited networks.
Arm C2, write from zero: build --from-zero instead of --checkpoint. The network is the object-grid DDQN network
(object_grid.net, single head) with every weight 0, every array editable; steps 2 to 4 are the same commands. The result is
judged against two fixed hand-written networks (reference --out DIR, then final --npz), not against the random ones.

Networks (C1): node-networks/checkpoints/2026-11-21_stage2-ddqn-1M/stage2_ddqn_s0, s1, s2, one attempt each, so no
network is picked by its score. They were trained with --fast-layers, so training from them (--init-from) needs
--fast-layers, and --eps-start 0.05 --eps-min 0.05 (a new run otherwise starts with fully random play).
"""
