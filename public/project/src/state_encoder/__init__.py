"""Stage 7 (B2): PPO on a small, pretrained, frozen state code.

Idea (Baruh): the game is deterministic, so the current state plus the action leaves very few possible
next states. Learn a small code (32 numbers) that keeps what is needed to predict the next state, freeze
it, and let PPO learn from the code instead of the pixels. Env, 2 actions, reward, budget, seeds and
evaluator are the ones of the pixel PPO runs; only the features differ.

    models.py    the encoder (one conv body for all kinds), decoder, latent predictor, encoder files
    data.py      collecting and reading the dataset (scripts/collect_encoder_data.py)
    train.py     training the encoders (scripts/train_encoder.py)
    probe.py     what each code kept: collapse check, prediction / reconstruction error, linear probes
    selfcheck.py quick checks

Three encoders, (4, 84, 84) uint8 -> 32 numbers, same architecture and same initial weights:
    autoencoder  reconstruct the whole 4-frame stack from the code (pixel MSE)
    next         predict the code of the state k = 1..4 actions later from code + actions (target = EMA
                 encoder, no gradient) + VICReg variance and covariance terms against collapse. No
                 reconstruction. Why k up to 4: the stack one action later shares 3 of its 4 frames with
                 the current one, so k = 1 can be mostly solved by copying; at k = 4 every frame is new.
    random       the untrained initial weights (control)
The code is standardised with a mean and std computed on the dataset's training split (stored in the
encoder file), for all three alike.

EXTRA EXPERIENCE, which the pixel baseline does not have (say it next to every result): the dataset is
50,000 agent steps of 1-1, half random play and half 5 trained agents (3 DDQN, 2 PPO) with eps 0.2.
Besides these 50,000 steps it inherits the training behind each of those agents (0.65-0.95M steps): they
decide which parts of the level the encoders have seen. 'autoencoder' and 'next' use it for their
weights; 'random' uses it only for the mean and std. The trained agents' checkpoints were picked by
their 1-1 evaluation score (data.PRIMARY_POLICIES), never by anything the encoders or their PPO runs scored.
1-2 (5,000 steps of random play) is for measurement only: never for training, standardisation or
selection.

Fixed budget: 30 epochs, the last epoch is saved; nothing is tuned on RL scores.
Not in git: data under runs/stage-7-innovation/b2-data/, encoders under runs/stage-7-innovation/b2-encoders/.
"""
