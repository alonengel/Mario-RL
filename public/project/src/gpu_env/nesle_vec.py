"""Super Mario Bros. on the GPU: an SB3 VecEnv over NeSLE's CUDA console (stage 8, --env-backend nesle).

Same game, rules and observation as the CPU pipeline (baseline_ddqn.env.make_env), so a network trained here is
evaluated, unchanged, on the original nes-py environment:

- Console: NeSLE (github.com/hbofz/NeSLE, MIT), built with nes-py's colour palette and an `export_fcs` binding
  (gpu-env/nesle-mario-rl.patch). One frame per kernel call; this class does the 4-frame skip itself.
- Start of every episode: a reset state per level whose CPU RAM equals nes-py's after `reset()` (make_states()).
- Reward, per frame and clipped to [-15, 15] as in gym-super-mario-bros 9.1.0: progress (new best x, 0 if the jump is
  over 5 px), clock, score / 100, 5 per coin, 5 per power-up level, +50 once at the flag, -25 when dying. Summed over
  the 4 frames of an agent step, like SkipFrame.
- Episode end: dying (state 0x0B or below the screen), dead (0x06) or flag, checked after every frame; the
  remaining frames of that step are not played. The in-game clock ends every other episode, as on the CPU.
- nes-py's animation skips, applied after every frame: change-area timer run down, pre-level timer run out while
  the player is busy. Unlike nes-py, a busy frame still counts as a frame of the agent step (nes-py plays extra
  frames the agent never sees). Small difference; the evaluation is on nes-py, so it cannot inflate a score.
- Observation: frame -> gymnasium luma grayscale -> torch bilinear antialiased 84x84, rounded -> stack of 4,
  as LumaGrayscaleObservation + TorchResizeObservation + FrameStackObservation (padding with the reset frame).

Measured against make_env (gpu-env/check/states_from_scratch.py, 2026-12-13, see gpu-env/README.md): same reward, x and
episode end at every step on all 32 levels with random play. Observations differ in 0.03-1.7 % of pixels.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

# RAM addresses (gym_super_mario_bros.smb_env)
X_PAGE, X_SCREEN, Y_PIXEL, Y_VIEWPORT = 0x6D, 0x86, 0x3B8, 0xB5
PLAYER_STATE, STATUS, LIFE, GAME_MODE, FLOAT_STATE = 0x0E, 0x756, 0x75A, 0x770, 0x1D
WORLD, STAGE, AREA = 0x75F, 0x75C, 0x760
SCORE, COINS, TIME = 0x7DE, 0x7ED, 0x7F8
PRELEVEL_TIMER, CHANGE_AREA_TIMER = 0x7A0, 0x6DE
ENEMY_TYPES = (0x16, 0x17, 0x18, 0x19, 0x1A)
BUSY_STATES = (0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x07)
STAGE_OVER_ENEMIES = (0x2D, 0x31)
BUTTONS = {"NOOP": 0, "A": 0x01, "B": 0x02, "select": 0x04, "start": 0x08, "up": 0x10, "down": 0x20,
           "left": 0x40, "right": 0x80}


def action_masks(actions: Sequence[Sequence[str]]) -> list[int]:
    """[["right"], ["right", "A"], ...] -> NES controller bytes."""
    return [sum(BUTTONS[b] for b in combo) for combo in actions]


def rom_bytes() -> bytes:
    import gym_super_mario_bros

    return (Path(gym_super_mario_bros.__file__).parent / "_roms" / "super-mario-bros.nes").read_bytes()


def _fcs_fields(data: bytes) -> dict[int, dict[str, tuple[int, int]]]:
    """{chunk tag: {field name: (offset, size)}} of an FCEUX-style state as NeSLE's export_fcs writes it."""
    if data[:4] != b"FCS\xff":
        raise ValueError("not an FCS state")
    pos, out = 16, {}
    while pos < len(data):
        tag, size = data[pos], int.from_bytes(data[pos + 1:pos + 5], "little")
        p, end, subs = pos + 5, pos + 5 + size, {}
        while p < end:
            name = bytes(data[p:p + 4]).rstrip(b"\0").decode("ascii")
            n = int.from_bytes(data[p + 4:p + 8], "little")
            subs[name] = (p + 8, n)
            p += 8 + n
        out[tag] = subs
        pos = end
    return out


def _resume_points(data: bytes, rom: bytes) -> list[tuple[str, bytes]]:
    """Every place in the game's NMI routine where nes-py's reset snapshot can have stopped, as console states.

    nes-py's RAM after reset() is a snapshot from the MIDDLE of the once-per-frame NMI routine: the frame counter is
    already up, but some or all of the 7 random-number bytes ($07A7-$07AD, a 56-bit register shifted one byte per loop
    pass) are not shifted yet, and the sprites and the game logic of that frame have not run. How many bytes are done
    (k = 0..7) differs per level. The state as built has the right stack (S $FC, return to the idle loop) and the NMI
    off; only the program counter, X, Y and the carry flag depend on k. The carry is the bit that fell out of byte
    k-1. It is not in the RAM, so both values are candidates for k = 1..6.

    History: the first version stopped anywhere in the routine (found by Alon, comms 2026-12-10T0747); the second put
    every level in the idle loop, which skipped the rest of this frame: invisible on 1-1, one frame late where Mario
    starts in the air (1-2, 2-2, 4-2)."""
    prg = rom[16:16 + 0x8000]
    head = prg.index(bytes.fromhex("E609A200A007ADA707")) + 2   # after INC FrameCounter: LDX #0, LDY #7, LDA $07A7
    loop = prg.index(bytes.fromhex("7EA707E888D0F9"), head)     # ROR $07A7,X / INX / DEY / BNE
    f = _fcs_fields(data)[1]

    def at(pc: int, k: int = 0, carry: int = 0) -> bytes:
        out = bytearray(data)
        out[f["PC"][0]:f["PC"][0] + 2] = (0x8000 + pc).to_bytes(2, "little")
        out[f["S"][0]] = 0xFC
        out[f["X"][0]], out[f["Y"][0]] = k, 7 - k
        out[f["P"][0]] = (out[f["P"][0]] & 0xFE) | carry
        return bytes(out)

    return ([("k0", at(head))] + [(f"k{k}c{c}", at(loop, k, c)) for k in range(1, 7) for c in (0, 1)]
            + [("k7", at(loop + 7, 7))])


# RAM the choice of the resume point is judged on: everything but the stack page and the sprite buffer
_JUDGED = np.r_[0x000:0x100, 0x300:0x800]


def _pick_resume_point(level: str, data: bytes, rom: bytes, frames: int = 24) -> bytes:
    """The resume point from which the GPU game plays nes-py's first frames with the same RAM (stack and sprite
    buffer aside). At most one byte may differ in a frame: the two emulators end a frame a few CPU cycles apart, so
    now and then a byte is read just before or after its update and is equal again one frame later. A wrong resume
    point differs in many bytes. Raises unless exactly one point fits."""
    import gym_super_mario_bros
    from nesle._cuda_core import CudaBatch

    names, states = zip(*_resume_points(data, rom))
    n = len(states)
    b = CudaBatch(n, 1, rom, list(states), np.arange(n, dtype=np.uint8))
    b.reset()
    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0")
    env.reset(seed=0)
    bad = np.zeros((frames, n), dtype=np.int64)
    for t in range(frames):
        mask = 0x80 if t % 8 < 6 else 0x81
        env.unwrapped.step(mask)
        b.step(np.full(n, mask, np.uint8), render_frame=False, copy_obs=False)
        bad[t] = (np.asarray(b.ram())[:, _JUDGED] != np.array(env.unwrapped.ram)[_JUDGED]).sum(1)
    env.close()
    fit = np.nonzero((bad <= 1).all(0))[0]
    if len(fit) != 1:
        raise RuntimeError(f"{level}: {len(fit)} resume points reproduce nes-py; RAM differences {dict(zip(names, bad.sum(0).tolist()))}")
    return states[int(fit[0])]


def make_states(levels: Sequence[str], out_dir: str | Path) -> dict[str, Path]:
    """One reset state per level, written once to out_dir/<level>.nmi.fcs (reused if present).

    Boots NeSLE from power-on into the level as nes-py's _skip_start_screen does, then copies nes-py's CPU RAM
    after reset() into it, so the episode starts from the same RAM. The processor is then put where nes-py stopped
    inside the NMI routine, found by playing nes-py's first frames (_pick_resume_point). Files of earlier versions
    (<level>.fcs) are ignored."""
    import gym_super_mario_bros
    from nesle._cuda_core import CudaBatch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rom, paths = rom_bytes(), {}
    for lv in levels:
        path = out_dir / f"{lv}.nmi.fcs"
        paths[lv] = path
        if path.is_file():
            continue
        env = gym_super_mario_bros.make(f"SuperMarioBros-{lv}-v0")
        env.reset(seed=0)
        target = np.array(env.unwrapped.ram, dtype=np.uint8)
        env.close()
        world, stage = (int(v) for v in lv.split("-"))
        area = int(target[AREA])
        b = CudaBatch(1, 1, rom)
        b.reset()

        def adv(mask: int) -> None:
            b.step(np.array([mask], np.uint8), render_frame=False, copy_obs=False)

        def clock() -> int:
            r = b.ram()[0]
            return int(r[TIME]) * 100 + int(r[TIME + 1]) * 10 + int(r[TIME + 2])

        adv(8)
        adv(0)
        for _ in range(2000):
            if clock() != 0:
                break
            adv(8)
            b.poke_ram(WORLD, world - 1)
            b.poke_ram(STAGE, stage - 1)
            b.poke_ram(AREA, area)
            adv(0)
            b.poke_ram(PRELEVEL_TIMER, 0)
        for _ in range(600):
            r = b.ram()[0]
            if int(r[GAME_MODE]) == 1 and int(r[0x772]) == 3 and int(r[PLAYER_STATE]) == 8:
                break
            adv(0)
            b.poke_ram(PRELEVEL_TIMER, 0)
        for a in np.nonzero(b.ram()[0] != target)[0]:
            b.poke_ram(int(a), int(target[a]))
        if not np.array_equal(b.ram()[0], target):
            raise RuntimeError(f"{lv}: could not match nes-py's start RAM")
        path.write_bytes(_pick_resume_point(lv, bytes(b.export_fcs(0)), rom))
    return paths


class NesleVecEnv(VecEnv):
    """n_envs consoles on one GPU; env i plays levels[i % len(levels)]."""

    def __init__(self, levels: Sequence[str], n_envs: int, actions: Sequence[Sequence[str]],
                 state_dir: str | Path, device: str = "cuda", skip: int = 4, stack: int = 4, size: int = 84) -> None:
        from nesle._cuda_core import CudaBatch

        self.levels = list(levels)
        self.env_levels = [self.levels[i % len(self.levels)] for i in range(n_envs)]
        paths = make_states(self.levels, state_dir)
        self.batch = CudaBatch(n_envs, 1, rom_bytes(), [paths[lv].read_bytes() for lv in self.levels],
                               np.array([i % len(self.levels) for i in range(n_envs)], dtype=np.uint8))
        self.device = torch.device(device)
        self.skip, self.stack, self.size = skip, stack, size
        self.masks = torch.tensor(action_masks(actions), dtype=torch.uint8, device=self.device)
        from baseline_ddqn.env import gray_lut  # the CPU pipeline's exact table (16 MB), so gray values match bit for bit

        self.gray_lut = torch.from_numpy(gray_lut()).to(self.device)
        obs_space = spaces.Box(0, 255, (stack, size, size), np.uint8)
        super().__init__(n_envs, obs_space, spaces.Discrete(len(actions)))
        self._actions: np.ndarray | None = None
        self.batch.reset()
        self._ram = torch.utils.dlpack.from_dlpack(self.batch.ram_device())  # live, writable view (n, 2048)
        self.frames = torch.zeros((n_envs, stack, size, size), dtype=torch.uint8, device=self.device)
        self._init_trackers(torch.ones(n_envs, dtype=torch.bool, device=self.device))
        self._fill_stack(torch.ones(n_envs, dtype=torch.bool, device=self.device))

    # --- RAM readers (all envs at once) ---
    def _digits(self, addr: int, n: int) -> torch.Tensor:
        r = self._ram[:, addr:addr + n].to(torch.int64)
        out = torch.zeros(r.shape[0], dtype=torch.int64, device=r.device)
        for k in range(n):
            out = out * 10 + r[:, k]
        return out

    def _x(self) -> torch.Tensor:
        return self._ram[:, X_PAGE].to(torch.int64) * 256 + self._ram[:, X_SCREEN].to(torch.int64)

    def _powerup(self) -> torch.Tensor:
        return torch.clamp(self._ram[:, STATUS].to(torch.int64), max=2)

    def _flag(self) -> torch.Tensor:
        world_over = self._ram[:, GAME_MODE] == 2
        et = self._ram[:, list(ENEMY_TYPES)]
        stage_over = ((et == STAGE_OVER_ENEMIES[0]) | (et == STAGE_OVER_ENEMIES[1])).any(1) & (self._ram[:, FLOAT_STATE] == 3)
        return world_over | stage_over

    def _dying(self) -> torch.Tensor:
        return (self._ram[:, PLAYER_STATE] == 0x0B) | (self._ram[:, Y_VIEWPORT] > 1)

    def _dead(self) -> torch.Tensor:
        return self._ram[:, PLAYER_STATE] == 0x06

    def _init_trackers(self, mask: torch.Tensor) -> None:
        names = ("x_max", "time_last", "score_last", "coins_last", "status_last")
        vals = (self._x(), self._digits(TIME, 3), self._digits(SCORE, 6), self._digits(COINS, 2), self._powerup())
        if not hasattr(self, "x_max"):
            for n, v in zip(names, vals):
                setattr(self, n, v.clone())
            self.completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return
        for n, v in zip(names, vals):
            getattr(self, n)[mask] = v[mask]
        self.completed[mask] = False

    def _frame_reward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """gym-super-mario-bros 9.1.0 reward of the frame just played, clipped; and termination."""
        x = self._x()
        d = x - self.x_max
        progress = torch.where((d > 0) & (d <= 5), d, torch.zeros_like(d))
        self.x_max = torch.where(d > 0, x, self.x_max)
        t = self._digits(TIME, 3)
        dt = t - self.time_last
        self.time_last = t
        clock = torch.where(dt > 0, torch.zeros_like(dt), dt)
        s = self._digits(SCORE, 6)
        ds = s - self.score_last
        self.score_last = s
        score = torch.where(ds > 0, ds.to(torch.float32) / 100, torch.zeros_like(ds, dtype=torch.float32))
        c = self._digits(COINS, 2)
        dc = c - self.coins_last
        dc = torch.where(dc < -50, dc + 100, dc)
        self.coins_last = c
        coins = torch.where(dc > 0, dc * 5, torch.zeros_like(dc))
        p = self._powerup()
        power = (p - self.status_last) * 5
        self.status_last = p
        flag = self._flag()
        complete = flag & ~self.completed
        self.completed |= flag
        dying, dead = self._dying(), self._dead()
        death = torch.where(dying | dead, -25, 0)
        r = progress + clock + coins + power + complete.to(torch.int64) * 50 + death
        r = r.to(torch.float32) + score
        return torch.clamp(r, -15.0, 15.0), dying | dead | flag

    def _observe(self) -> torch.Tensor:
        self.batch.render_device()
        rgb = torch.utils.dlpack.from_dlpack(self.batch.frames_device())  # (n, 240, 256, 3) uint8
        key = (rgb[..., 0].to(torch.int64) << 16) | (rgb[..., 1].to(torch.int64) << 8) | rgb[..., 2].to(torch.int64)
        gray = self.gray_lut[key].to(torch.float32)[:, None]
        small = F.interpolate(gray, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return small[:, 0].round_().clamp_(0, 255).to(torch.uint8)

    def _fill_stack(self, mask: torch.Tensor) -> None:
        f = self._observe()
        self.frames[mask] = f[mask][:, None].expand(-1, self.stack, -1, -1)

    def _info(self, i: int, ram: np.ndarray, flag: bool) -> dict:
        x = int(ram[X_PAGE]) * 256 + int(ram[X_SCREEN])
        dig = lambda a, n: int("".join(str(int(v)) for v in ram[a:a + n]))  # noqa: E731
        return {"x_pos": x, "y_pos": 255 - int(ram[Y_PIXEL]), "flag_get": flag, "score": dig(SCORE, 6),
                "coins": dig(COINS, 2), "time": dig(TIME, 3), "life": int(ram[LIFE]), "level": self.env_levels[i],
                "world": int(ram[WORLD]) + 1, "stage": int(ram[STAGE]) + 1}

    # --- VecEnv API ---
    def reset(self) -> np.ndarray:
        self.batch.reset()
        allm = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._init_trackers(allm)
        self._fill_stack(allm)
        return self.frames.cpu().numpy()

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions)

    def step_wait(self):
        n = self.num_envs
        a = torch.as_tensor(self._actions, device=self.device).long().reshape(n)
        masks = self.masks[a]
        total = torch.zeros(n, dtype=torch.float32, device=self.device)
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        flag_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        for _ in range(self.skip):
            live_masks = torch.where(done, torch.zeros_like(masks), masks)
            self.batch.step_device(live_masks.contiguous(), auto_reset=False, synchronize=True)
            r, end = self._frame_reward()
            total += torch.where(done, torch.zeros_like(r), r)
            flag_any |= self._flag() & ~done
            done |= end
            # nes-py's _did_step skips (envs still running only)
            ca = self._ram[:, CHANGE_AREA_TIMER]
            run = ~done
            self._ram[:, CHANGE_AREA_TIMER] = torch.where(run & (ca > 1) & (ca < 255), torch.ones_like(ca), ca)
            busy = torch.zeros(n, dtype=torch.bool, device=self.device)
            st = self._ram[:, PLAYER_STATE]
            for b in BUSY_STATES:
                busy |= st == b
            busy |= self._ram[:, GAME_MODE] == 2
            pre = self._ram[:, PRELEVEL_TIMER]
            self._ram[:, PRELEVEL_TIMER] = torch.where(run & busy, torch.zeros_like(pre), pre)
            if bool(done.all()):
                break
        obs_new = self._observe()
        self.frames = torch.cat([self.frames[:, 1:], obs_new[:, None]], 1)
        ram_np = self._ram.cpu().numpy()
        done_np, flag_np = done.cpu().numpy(), flag_any.cpu().numpy()
        infos = [self._info(i, ram_np[i], bool(flag_np[i])) for i in range(n)]
        if done_np.any():
            for i in np.nonzero(done_np)[0]:
                infos[i]["terminal_observation"] = self.frames[i].cpu().numpy()
            self.batch.reset_envs(done_np.astype(np.uint8))
            self._init_trackers(done)
            self._fill_stack(done)
        return self.frames.cpu().numpy(), total.cpu().numpy(), done_np, infos

    def close(self) -> None:
        self.batch = None

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._idx(indices))

    def set_attr(self, attr_name, value, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(f"NesleVecEnv has no per-env method {method_name!r} (resume starts new episodes)")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def seed(self, seed=None):
        return [None] * self.num_envs

    def _idx(self, indices):
        if indices is None:
            return list(range(self.num_envs))
        return [indices] if isinstance(indices, int) else list(indices)
