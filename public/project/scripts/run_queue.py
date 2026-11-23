"""Local job-queue runner: runs training jobs from a folder, no Claude session and no listener needed.

    python public/project/scripts/run_queue.py                 (watch the default queue, run jobs)
    python public/project/scripts/run_queue.py --exit-when-idle
    python public/project/scripts/run_queue.py --status        (print the queue state and exit)
    python public/project/scripts/run_queue.py --dry-run       (show what would start, start nothing)

Full guide: public/stages/stage-0-environment/RUNNING.md. Standard library only (no torch/numpy
import here); one Python process that starts one child process per job.

Queue folder (--queue, default env MARIO_QUEUE, else <repo>/../queue, i.e. next to the clone):
    pending/   job files waiting (drop new ones here)     running/  started jobs
    done/      finished (or already finished) jobs         failed/   gave up (retries spent / refused)
    logs/<job>/attempt<N>.log   the child's stdout+stderr
    queue_state.json            the runner's state (atomic rewrite), queue.log (append-only)
    STOP                        create it to stop the runner gracefully (= Ctrl+C)

Job file = the comms-protocol / listener job format (public/docs/agent-instructions/comms-protocol.md,
alon/compute/listener-spec-proposed.md): a `---` front matter of `name: value` lines, then free
text. Read here: type (must be job), status (open or missing = runnable; draft = skipped;
cancelled = moved to done/), command (one `python <script.py> args` call, {out} = the run folder),
commit, priority (high|normal|low), budget (e.g. 45m, 6h: wall-clock limit, STOP then kill),
gpu (run only if in --accept-gpu, default cuda,any). Local-only optional fields: resources
(ppo|ddqn|<slots>), retries (K), run_dir (folder under --runs-root; default the file name stem).

Rules:
- {out} -> <runs-root>/<run_dir or job stem> (--runs-root, default env MARIO_RUNS, else
  <repo>/../runs/queue). The same job always gets the same folder, so a relaunch resumes it.
- A job whose <out>/summary.json says "finished" is not run again (moved to done/).
- Resource classes (CPU slots, --cpu-slots default 12 = PLAN.md section 3.2 for this PC: 1 PPO with
  8 envs + 2 DDQN, or 4 DDQN): ppo = --n-envs (default 8) slots, ddqn = 2 slots, other = 1. RAM
  classes (--ram-gb default 28): ppo 6 GB, ddqn 6 GB (replay buffer 3.5 GB at 100k), other 1 GB.
  Order: priority, then PPO before DDQN (PLAN.md: longest-CPU jobs first), then file name.
- Trainer jobs (train_baseline_ddqn.py, train_ppo.py) get --snapshot-every injected when the
  command has none (--auto-snapshot, default 100000 for DDQN and 25000 for PPO; 0,0 = off).
  Snapshots do not change the results (bit-identical, RUNNING.md), they make the job resumable.
- A relaunch (after a crash, a kill, a reboot or a runner stop) adds --resume: the trainer
  continues from its newest snapshot (bit-identical to an uninterrupted run on CPU or with
  --deterministic; RUNNING.md section 2 lists the limits).
- Exit code != 0 counts as a failure: retried up to K times (--retries, default 2, or the job's
  retries:) after a backoff of --backoff s x 2^(n-1). Interruptions (runner stop, reboot,
  runner killed) do not count as failures (at most --max-interrupts relaunches).
- A STOP file in <out> that the runner did not write blocks the job (it stays pending, logged).
- Ctrl+C or <queue>/STOP: no new starts, STOP is written into every running job's <out>, the
  runner waits --grace s (default 180; a DDQN snapshot at an episode boundary takes ~20 s on
  the HDD), then kills what is left, puts the jobs back to pending (resumable) and exits 0.
  A second Ctrl+C kills at once.
- Restartable: on start, jobs in running/ whose process is still alive (same PID and creation
  time, e.g. the runner was killed but its children were not) are adopted, the others are put
  back to pending as interrupted. A lock (queue_state.json: runner pid) stops two runners on one
  queue.
- Optional: --threads N sets OMP_NUM_THREADS/MKL_NUM_THREADS for every job (fewer torch threads under
  contention; may change CPU float summation order, so not bit-identical to an uncapped run);
  --affinity 0xMASK / --fast-cores (0xFFFF = the 16 P-core threads of the i7-14700) pins every job
  (and its worker processes, which inherit it) to those logical CPUs. Both off by default.

This runner is a local tool, not a listener job: it starts processes, which job code may not do.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SUBDIRS = ("pending", "running", "done", "failed", "logs")
PRIORITY = {"high": 0, "normal": 1, "low": 2}
KNOWN_FIELDS = {"from", "to", "type", "status", "command", "commit", "priority", "budget", "gpu", "re",
                "resources", "retries", "run_dir"}
FORBIDDEN = set("|&;<>^%$!*?()~#'`")  # listener command rules (no shell)
TRAINERS = {"train_baseline_ddqn.py": "ddqn", "train_ppo.py": "ppo"}
RAM_GB = {"ppo": 6.0, "ddqn": 6.0, "other": 1.0}
IS_WIN = os.name == "nt"


# --- small helpers ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, data) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2 * (i + 1))
    os.replace(tmp, path)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def parse_duration(s: str | None) -> float | None:
    if not s:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", s)
    if not m:
        raise ValueError(f"bad duration {s!r} (use e.g. 90s, 45m, 6h)")
    return float(m.group(1)) * {"": 3600, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def git_head(repo: Path) -> str | None:
    """HEAD commit of `repo`, read as plain text (worktrees + packed-refs), no git process."""
    try:
        git = repo / ".git"
        if git.is_file():
            git = Path(git.read_text(encoding="utf-8").split(":", 1)[1].strip())
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(":", 1)[1].strip()
        common = git
        if (git / "commondir").is_file():
            common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
        for base in (git, common):
            if (base / ref).is_file():
                return (base / ref).read_text(encoding="utf-8").strip()
        packed = common / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return None


# --- processes (Windows via ctypes, POSIX via os) ----------------------------------------------
if IS_WIN:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    _k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _QUERY, _SET_INFO, _STILL_ACTIVE = 0x1000, 0x0200, 259


def process_create_time(pid: int) -> int | None:
    """An id for (pid, start): Windows FILETIME of creation; POSIX /proc start time or 0. None = not alive."""
    if IS_WIN:
        h = _k32.OpenProcess(_QUERY, False, int(pid))
        if not h:
            return None
        try:
            code = wintypes.DWORD()
            if not _k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != _STILL_ACTIVE:
                return None
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            if not _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                return None
            return (c.dwHighDateTime << 32) | c.dwLowDateTime
        finally:
            _k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return None
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().split()[21])
    except (OSError, IndexError, ValueError):
        return 0


def alive(pid: int | None, create_time: int | None) -> bool:
    if not pid:
        return False
    ct = process_create_time(pid)
    return ct is not None and (create_time is None or ct == create_time)


def set_affinity(pid: int, mask: int) -> bool:
    if IS_WIN:
        h = _k32.OpenProcess(_SET_INFO | _QUERY, False, int(pid))
        if not h:
            return False
        try:
            return bool(_k32.SetProcessAffinityMask(h, mask))
        finally:
            _k32.CloseHandle(h)
    try:
        os.sched_setaffinity(pid, {i for i in range(mask.bit_length()) if mask >> i & 1})
        return True
    except (AttributeError, OSError):
        return False


def kill_tree(pid: int) -> None:
    if IS_WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            pass


# --- job files -----------------------------------------------------------------------------------
class JobError(ValueError):
    pass


def parse_job(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise JobError("no front matter (the file must start with ---)")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise JobError("front matter not closed (second --- missing)") from None
    fields, unknown = {}, []
    for raw in lines[1:end]:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if ":" not in raw:
            raise JobError(f"bad header line {raw!r} (want name: value)")
        name, value = raw.split(":", 1)
        name = name.strip().lower()
        value = value.strip() if name == "command" else value.split("#", 1)[0].strip()
        if name not in KNOWN_FIELDS:
            unknown.append(name)
        fields[name] = value
    if fields.get("type", "job") != "job":
        raise JobError(f"type is {fields.get('type')!r}, not job")
    if not fields.get("command"):
        raise JobError("no command")
    fields["_unknown"] = unknown
    return fields


def split_command(cmd: str) -> list[str]:
    """Listener rule: split at spaces, double quotes group words, no shell characters."""
    bad = sorted(set(cmd) & FORBIDDEN)
    if bad:
        raise JobError(f"command has forbidden characters {''.join(bad)} (no shell: one python call)")
    if "\n" in cmd or "\r" in cmd:
        raise JobError("command has a line break")
    words, cur, quoted, any_char = [], [], False, False
    for ch in cmd:
        if ch == '"':
            quoted, any_char = not quoted, True
        elif ch.isspace() and not quoted:
            if cur or any_char:
                words.append("".join(cur))
            cur, any_char = [], False
        else:
            cur.append(ch)
    if quoted:
        raise JobError("unbalanced double quote")
    if cur or any_char:
        words.append("".join(cur))
    return words


def build_argv(words: list[str], python: str, repo: Path) -> tuple[list[str], str]:
    """['python', ['-u'], 'path/script.py', args...] -> real argv. Returns (argv, script name)."""
    if not words or words[0] != "python":
        raise JobError("the first word must be python")
    rest = words[1:]
    flags = []
    while rest and rest[0] == "-u":
        flags.append(rest.pop(0))
    if not rest or not rest[0].endswith(".py"):
        raise JobError("python must be followed by a .py file (no -c, no -m)")
    script = rest[0]
    if re.match(r"^[A-Za-z]:|^[/\\]", script) or ".." in Path(script).parts or "://" in script:
        raise JobError("the script must be a relative path from the repo root (no drive, no .., no URL)")
    if not (repo / script).is_file():
        raise JobError(f"script {script} not found in {repo}")
    return [python, *flags, str(repo / script), *rest[1:]], Path(script).name


def arg_value(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


# --- the runner ------------------------------------------------------------------------------------
class Runner:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.q = Path(a.queue).resolve()
        self.runs = Path(a.runs_root).resolve()
        self.repo = Path(a.repo).resolve()
        for d in SUBDIRS if not a.dry_run else ():  # --dry-run changes nothing on disk
            (self.q / d).mkdir(parents=True, exist_ok=True)
        self.state_path = self.q / "queue_state.json"
        self.log_path = self.q / "queue.log"
        self.state = read_json(self.state_path) or {}
        self.state.setdefault("jobs", {})
        self.procs: dict[str, subprocess.Popen] = {}  # live children started by this runner instance
        self.stopping = False
        self.hard_stop = False
        self.planned: list[tuple[int, float]] = []  # --dry-run: what would be running
        self.noted: set[str] = set()  # one log line per (job, reason) while it waits
        self.auto_snap = {"ddqn": a.auto_snapshot[0], "ppo": a.auto_snapshot[1]}

    # -- bookkeeping --
    def log(self, msg: str) -> None:
        line = f"{now_iso()} {msg}"
        print(line, flush=True)
        if self.a.dry_run:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save(self) -> None:
        if self.a.dry_run:  # --dry-run changes nothing on disk
            return
        self.state["updated_at"] = now_iso()
        atomic_write_json(self.state_path, self.state)

    def job(self, name: str) -> dict:
        return self.state["jobs"].setdefault(name, {"state": "new", "attempts": 0, "failures": 0,
                                                    "interrupts": 0, "history": []})

    def note_once(self, name: str, reason: str) -> None:
        if (name, reason) not in self.noted:
            self.noted.add((name, reason))
            self.log(f"[{name}] waiting: {reason}")

    def move(self, name: str, src: str, dst: str) -> Path:
        s, d = self.q / src / f"{name}.md", self.q / dst / f"{name}.md"
        if self.a.dry_run:
            self.log(f"[{name}] DRY RUN would move {src}/ -> {dst}/")
            return d
        if not s.exists():  # moved or deleted by hand meanwhile
            self.log(f"[{name}] note: {s} is gone; state only")
            return d
        if d.exists():  # an older copy (e.g. the same job queued again): keep the newest
            d.unlink()
        shutil.move(str(s), str(d))
        return d

    # -- lock --
    def acquire_lock(self) -> None:
        if self.a.dry_run:
            return
        r = self.state.get("runner") or {}
        if r.get("pid") and r.get("pid") != os.getpid() and alive(r.get("pid"), r.get("create_time")):
            raise SystemExit(f"another runner (pid {r['pid']}, started {r.get('started_at')}) is using {self.q}")
        self.state["runner"] = {"pid": os.getpid(), "create_time": process_create_time(os.getpid()),
                                "started_at": now_iso(), "repo": str(self.repo), "runs_root": str(self.runs),
                                "git_head": git_head(self.repo), "cpu_slots": self.a.cpu_slots,
                                "ram_gb": self.a.ram_gb, "max_parallel": self.a.max_parallel}
        self.save()

    def release_lock(self) -> None:
        if (self.state.get("runner") or {}).get("pid") == os.getpid():
            self.state["runner"]["pid"] = None
            self.state["runner"]["stopped_at"] = now_iso()
            self.save()

    # -- recovery after a restart --
    def recover(self) -> None:
        names = {f.stem for f in (self.q / "running").glob("*.md")}
        names |= {n for n, j in self.state["jobs"].items() if j.get("state") == "running"}
        for name in sorted(names):
            j = self.job(name)
            where = "running" if (self.q / "running" / f"{name}.md").exists() else "pending"
            if alive(j.get("pid"), j.get("pid_create_time")):
                j["state"] = "running"
                if where == "pending":
                    self.move(name, "pending", "running")
                self.log(f"[{name}] adopted: pid {j['pid']} from an earlier runner is still alive")
                continue
            if where == "pending" and not (self.q / "pending" / f"{name}.md").exists():
                j["state"], j["pid"] = "lost", None  # state said running but the job file is gone
                continue
            j["state"], j["pid"] = "interrupted", None
            j["interrupts"] += 1
            j["history"].append({"at": now_iso(), "event": "interrupted (runner restart: process gone)"})
            if where == "running":
                self.move(name, "running", "pending")
            self.log(f"[{name}] interrupted earlier (process gone) -> pending, will resume")
        self.save()

    # -- resources --
    def classify(self, fields: dict, argv: list[str], script: str) -> tuple[str, int, float]:
        res = (fields.get("resources") or "").strip().lower()
        kind = TRAINERS.get(script, "other")
        if res in ("ppo", "ddqn", "other"):
            kind = res
        if res.isdigit():
            slots = int(res)
        elif kind == "ppo":
            slots = int(arg_value(argv, "--n-envs") or 8)
        elif kind == "ddqn":
            slots = self.a.ddqn_slots
        else:
            slots = 1
        return kind, max(1, slots), RAM_GB[kind]

    def in_use(self) -> tuple[int, float, int]:
        slots, ram, n = sum(s for s, _ in self.planned), sum(r for _, r in self.planned), len(self.planned)
        for j in self.state["jobs"].values():
            if j.get("state") == "running":
                slots += j.get("slots", 1)
                ram += j.get("ram_gb", 1.0)
                n += 1
        return slots, ram, n

    # -- launching --
    def pending_jobs(self) -> list[tuple]:
        items = []
        for f in sorted((self.q / "pending").glob("*.md")):
            name = f.stem
            try:
                fields = parse_job(f)
                argv, script = build_argv(split_command(fields["command"]), self.a.python, self.repo)
            except (JobError, OSError, UnicodeDecodeError) as exc:
                self.reject(name, f"bad job file: {exc}")
                continue
            kind, slots, ram = self.classify(fields, argv, script)
            prio = PRIORITY.get((fields.get("priority") or "normal").lower(), 1)
            items.append((prio, 0 if kind == "ppo" else 1, name, fields, argv, script, kind, slots, ram))
        items.sort(key=lambda t: t[:3])
        return items

    def reject(self, name: str, reason: str) -> None:
        j = self.job(name)
        j.update(state="rejected", reason=reason, ended_at=now_iso())
        j["history"].append({"at": now_iso(), "event": f"rejected: {reason}"})
        self.move(name, "pending", "failed")
        self.log(f"[{name}] REJECTED -> failed/: {reason}")
        self.save()

    def out_dir(self, name: str, fields: dict) -> Path:
        rel = fields.get("run_dir") or name
        if re.match(r"^[A-Za-z]:|^[/\\]", rel) or ".." in Path(rel).parts:
            raise JobError("run_dir must be a relative folder under --runs-root")
        return self.runs / rel

    def try_start(self) -> None:
        for prio, _, name, fields, argv, script, kind, slots, ram in self.pending_jobs():
            if self.stopping:
                return
            j = self.job(name)
            if j.get("state") == "running":  # (recover() keeps files and state consistent; belt and braces)
                continue
            status = (fields.get("status") or "open").lower()
            if status == "cancelled":
                j.update(state="cancelled", ended_at=now_iso())
                self.move(name, "pending", "done")
                self.log(f"[{name}] status cancelled -> done/ (not run)")
                self.save()
                continue
            if status != "open":
                self.note_once(name, f"status {status!r} (only open jobs run)")
                continue
            gpu = (fields.get("gpu") or "any").lower()
            if gpu not in self.a.accept_gpu:
                self.note_once(name, f"gpu {gpu!r} not in --accept-gpu {','.join(self.a.accept_gpu)}")
                continue
            if j.get("not_before") and time.time() < j["not_before"]:
                continue
            try:
                out = self.out_dir(name, fields)
            except JobError as exc:
                self.reject(name, str(exc))
                continue
            s = read_json(out / "summary.json") or {}
            if s.get("status") == "finished":
                j.update(state="done", out=str(out), ended_at=now_iso(), summary_status="finished")
                j["history"].append({"at": now_iso(), "event": "already finished (summary.json), not run"})
                self.move(name, "pending", "done")
                self.log(f"[{name}] already finished in {out} -> done/")
                self.save()
                continue
            if (out / "STOP").exists() and not j.get("stop_by_runner"):
                self.note_once(name, f"{out / 'STOP'} exists and was not written by the runner (delete it to run)")
                continue
            used_slots, used_ram, n = self.in_use()
            if n >= self.a.max_parallel or used_slots + slots > self.a.cpu_slots or used_ram + ram > self.a.ram_gb:
                if n == 0 and (slots > self.a.cpu_slots or ram > self.a.ram_gb):
                    self.reject(name, f"needs {slots} slots / {ram} GB, more than --cpu-slots {self.a.cpu_slots} "
                                      f"/ --ram-gb {self.a.ram_gb}")
                continue
            commit = (fields.get("commit") or "").strip()
            head = git_head(self.repo)
            if commit and head and not head.startswith(commit.lower()):
                msg = f"job commit {commit} != repo HEAD {head[:10]}"
                if self.a.commit_mismatch == "skip":
                    self.note_once(name, msg + " (--commit-mismatch skip)")
                    continue
                if (name, "commit") not in self.noted:
                    self.noted.add((name, "commit"))
                    self.log(f"[{name}] warning: {msg}; running the working tree of {self.repo}")
            self.start(name, fields, argv, script, kind, slots, ram, out, head)

    def start(self, name, fields, argv, script, kind, slots, ram, out: Path, head) -> None:
        j = self.job(name)
        argv = [str(out) if w == "{out}" else w.replace("{out}", str(out)) for w in argv]
        if kind in ("ddqn", "ppo") and TRAINERS.get(script) and "--snapshot-every" not in argv \
                and self.auto_snap.get(kind):
            argv += ["--snapshot-every", str(self.auto_snap[kind])]
        relaunch = j["attempts"] > 0 or j.get("state") == "interrupted"
        if relaunch and TRAINERS.get(script) and "--resume" not in argv and "--fresh" not in argv:
            argv.append("--resume")
        if self.a.dry_run:  # before any change on disk (run folder, STOP file)
            self.log(f"[{name}] DRY RUN would start ({kind}, {slots} slots, {ram} GB): {' '.join(argv)}")
            self.planned.append((slots, ram))
            return
        out.mkdir(parents=True, exist_ok=True)
        if j.get("stop_by_runner") and (out / "STOP").exists():
            (out / "STOP").unlink()
        j["stop_by_runner"], j["timed_out"], j["kill_now"] = False, False, False
        if fields.get("retries", "").strip().isdigit():
            j["retries_override"] = int(fields["retries"])
        j["attempts"] += 1
        logdir = self.q / "logs" / name
        logdir.mkdir(parents=True, exist_ok=True)
        logf = logdir / f"attempt{j['attempts']}.log"
        env = dict(os.environ)
        env.pop("MARIO_COMMIT", None)  # the trainer reads the commit from .git
        env.update(MARIO_OUT=str(out), MARIO_JOB=f"{name}.md", MARIO_RUN_ID=f"{name}#{j['attempts']}",
                   PYTHONUNBUFFERED="1")
        if self.a.threads:
            env.update(OMP_NUM_THREADS=str(self.a.threads), MKL_NUM_THREADS=str(self.a.threads))
        kwargs = {}
        if IS_WIN:  # own hidden console: Ctrl+C / closing the runner's window does not reach the job
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000  # CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        with open(logf, "ab") as lf:
            p = subprocess.Popen(argv, cwd=str(self.repo), stdout=lf, stderr=subprocess.STDOUT, env=env, **kwargs)
        if self.a.affinity:
            if not set_affinity(p.pid, self.a.affinity):
                self.log(f"[{name}] warning: could not set CPU affinity {hex(self.a.affinity)}")
        self.procs[name] = p
        budget = parse_duration(fields.get("budget")) if fields.get("budget") else None
        j.update(state="running", pid=p.pid, pid_create_time=process_create_time(p.pid), out=str(out),
                 argv=argv, kind=kind, slots=slots, ram_gb=ram, started_at=now_iso(), started_ts=time.time(),
                 budget_s=budget, log=str(logf), git_head=head, stop_sent_ts=None, resumed=relaunch)
        j["history"].append({"at": now_iso(), "event": f"start attempt {j['attempts']}"
                                                       + (" (--resume)" if "--resume" in argv else ""), "pid": p.pid})
        self.move(name, "pending", "running")
        self.log(f"[{name}] START attempt {j['attempts']} pid {p.pid} ({kind}, {slots} slots) -> {out}")
        self.log(f"[{name}]   argv: {' '.join(argv)}")
        self.save()

    # -- watching --
    def write_stop(self, name: str, why: str) -> None:
        j = self.job(name)
        out = Path(j["out"])
        try:
            (out / "STOP").write_text(f"run_queue: {why} at {now_iso()}\n", encoding="utf-8")
        except OSError as exc:
            self.log(f"[{name}] could not write STOP: {exc}")
        j["stop_by_runner"], j["stop_sent_ts"], j["stop_why"] = True, time.time(), why
        self.log(f"[{name}] STOP written ({why})")
        self.save()

    def poll(self) -> None:
        for name, j in list(self.state["jobs"].items()):
            if j.get("state") != "running":
                continue
            p = self.procs.get(name)
            if p is not None:
                rc = p.poll()
                running = rc is None
            else:  # adopted from an earlier runner: no exit code, only liveness
                running, rc = alive(j.get("pid"), j.get("pid_create_time")), None
            if running:
                if j.get("budget_s") and not j.get("stop_sent_ts") and time.time() - j["started_ts"] > j["budget_s"]:
                    self.write_stop(name, f"budget {j['budget_s']:.0f} s")
                    j["timed_out"] = True
                if j.get("kill_now") or (j.get("stop_sent_ts") and time.time() - j["stop_sent_ts"] > self.a.grace):
                    self.log(f"[{name}] still alive after STOP ({'second stop request' if j.get('kill_now') else f'{self.a.grace:.0f} s grace'}): "
                             f"killing the process tree")
                    kill_tree(j["pid"])
                    j["kill_now"] = False
                continue
            self.procs.pop(name, None)
            self.finish(name, j, rc)

    def finish(self, name: str, j: dict, rc: int | None) -> None:
        out = Path(j["out"])
        s = read_json(out / "summary.json") or {}
        status = s.get("status")
        j.update(rc=rc, ended_at=now_iso(), summary_status=status, pid=None)
        wall = time.time() - j.get("started_ts", time.time())
        if status == "finished" or (rc == 0 and not status):
            j["state"] = "done"
            dst = "done"
        elif j.get("timed_out"):
            j["state"], dst = "timeout", "failed"
        elif j.get("stop_by_runner"):  # our own STOP (runner stopping): resumable, not a failure
            j["state"], dst = "interrupted", "pending"
            j["interrupts"] += 1
        elif rc == 0 and status == "stopped":  # someone else's STOP file: leave it to a human
            j["state"], dst = "stopped", "failed"
        else:
            j["failures"] += 1
            retries = j["retries_override"] if j.get("retries_override") is not None else self.a.retries
            if j["failures"] <= retries:
                delay = self.a.backoff * 2 ** (j["failures"] - 1)
                j["state"], dst, j["not_before"] = "retry-wait", "pending", time.time() + delay
                self.log(f"[{name}] failed (rc {rc}, status {status}); retry {j['failures']}/{retries} in {delay:.0f} s")
            else:
                j["state"], dst = "failed", "failed"
        if j["interrupts"] > self.a.max_interrupts and dst == "pending":
            j["state"], dst = "failed", "failed"
            self.log(f"[{name}] more than --max-interrupts {self.a.max_interrupts} interruptions: giving up")
        j["history"].append({"at": now_iso(), "event": f"ended: {j['state']}", "rc": rc, "summary_status": status,
                             "wall_s": round(wall, 1)})
        self.move(name, "running", dst)
        self.log(f"[{name}] END rc {rc} summary {status} after {wall / 60:.1f} min -> {dst}/ ({j['state']})")
        self.save()

    # -- main loop --
    def request_stop(self, why: str) -> None:
        if self.stopping:
            if not self.hard_stop:
                self.hard_stop = True
                self.log("second stop request: killing every running job now")
                for name, j in self.state["jobs"].items():
                    if j.get("state") == "running" and j.get("pid"):
                        j["kill_now"] = True  # poll() kills at once
            return
        self.stopping = True
        self.log(f"stop requested ({why}): no new jobs; STOP goes to every running job")
        for name, j in self.state["jobs"].items():
            if j.get("state") == "running":
                self.write_stop(name, f"runner stop ({why})")

    def run(self) -> int:
        self.acquire_lock()
        self.log(f"runner start pid {os.getpid()} queue {self.q} runs {self.runs} repo {self.repo} "
                 f"(HEAD {str(git_head(self.repo))[:10]}) slots {self.a.cpu_slots} ram {self.a.ram_gb} GB "
                 f"max {self.a.max_parallel} auto-snapshot ddqn {self.auto_snap['ddqn']} ppo {self.auto_snap['ppo']}")
        if not self.a.dry_run:
            self.recover()
        signal.signal(signal.SIGINT, lambda *_: self.request_stop("Ctrl+C"))
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, lambda *_: self.request_stop("Ctrl+Break"))
        stop_file = self.q / "STOP"
        try:
            while True:
                if stop_file.exists() and not self.stopping:
                    self.request_stop(f"{stop_file}")
                self.poll()
                if not self.stopping:
                    self.try_start()
                    if self.a.dry_run:
                        return 0
                _, _, n = self.in_use()
                if self.stopping and n == 0:
                    break
                if self.a.exit_when_idle and n == 0 and not self.waiting_soon():
                    self.log("queue idle: nothing running, nothing startable -> exit")
                    break
                time.sleep(self.a.poll)
        finally:
            if stop_file.exists() and self.stopping:
                try:
                    stop_file.unlink()  # consumed; a restarted runner must not stop at once
                except OSError:
                    pass
            self.release_lock()
            self.log(f"runner exit (pid {os.getpid()})")
        return 0

    def waiting_soon(self) -> bool:
        """True while a pending job waits only for its retry backoff (so --exit-when-idle waits for it)."""
        for f in (self.q / "pending").glob("*.md"):
            j = self.state["jobs"].get(f.stem) or {}
            if j.get("not_before") and j["not_before"] > time.time():
                return True
        return False


def print_status(q: Path) -> int:
    st = read_json(q / "queue_state.json") or {}
    r = st.get("runner") or {}
    live = bool(r.get("pid")) and alive(r.get("pid"), r.get("create_time"))
    print(f"queue {q}  runner {'pid ' + str(r.get('pid')) + ' (alive)' if live else 'not running'}  "
          f"updated {st.get('updated_at')}")
    for d in ("pending", "running", "done", "failed"):
        files = sorted(p.stem for p in (q / d).glob("*.md"))
        print(f"  {d:8s} {len(files):3d}  {', '.join(files)}")
    for name, j in sorted((st.get("jobs") or {}).items()):
        out = Path(j["out"]) if j.get("out") else None
        s = read_json(out / "summary.json") if out else None
        prog = ""
        if s:
            t = s.get("totals") or {}
            prog = f" summary {s.get('status')} steps {t.get('steps', s.get('progress_step'))}"
        print(f"  - {name}: {j.get('state')} attempts {j.get('attempts')} failures {j.get('failures')} "
              f"interrupts {j.get('interrupts')}{prog}")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", default=os.environ.get("MARIO_QUEUE") or str(REPO.parent / "queue"),
                   help="queue folder with pending/ running/ done/ failed/ (default: env MARIO_QUEUE, else "
                        "<repo>/../queue)")
    p.add_argument("--runs-root", default=os.environ.get("MARIO_RUNS") or str(REPO.parent / "runs" / "queue"),
                   help="{out} = <runs-root>/<run_dir or job name> (default: env MARIO_RUNS, else <repo>/../runs/queue)")
    p.add_argument("--repo", default=str(REPO), help="repo whose scripts run (default: the one holding this file)")
    p.add_argument("--python", default=sys.executable, help="interpreter for the jobs' `python` (default: this one)")
    p.add_argument("--max-parallel", type=int, default=4)
    p.add_argument("--cpu-slots", type=int, default=12,
                   help="CPU slots (default 12: 1 PPO x 8 envs + 2 DDQN, or 4 DDQN; PLAN.md section 3.2)")
    p.add_argument("--ddqn-slots", type=int, default=2, help="slots per DDQN job (1-2; default 2)")
    p.add_argument("--ram-gb", type=float, default=28.0, help="RAM budget for all jobs (default 28 of 32 GB)")
    p.add_argument("--accept-gpu", default="cuda,any", help="job gpu: values run here (default cuda,any)")
    p.add_argument("--auto-snapshot", default="100000,25000",
                   help="DDQN,PPO --snapshot-every injected into trainer commands without one (0,0 = off)")
    p.add_argument("--retries", type=int, default=2, help="relaunches after a failure (exit code != 0)")
    p.add_argument("--backoff", type=float, default=60.0, help="seconds before retry n: backoff x 2^(n-1)")
    p.add_argument("--max-interrupts", type=int, default=20, help="give up after this many interruptions")
    p.add_argument("--grace", type=float, default=180.0, help="seconds between STOP and a hard kill")
    p.add_argument("--poll", type=float, default=5.0, help="seconds between checks")
    p.add_argument("--commit-mismatch", choices=["warn", "skip"], default="warn",
                   help="job commit: != repo HEAD: run the working tree with a warning (default) or skip")
    p.add_argument("--threads", type=int, default=0, help="OMP/MKL threads per job (0 = leave alone)")
    p.add_argument("--affinity", type=lambda s: int(s, 0), default=0, help="CPU affinity mask for jobs, e.g. 0xFFFF")
    p.add_argument("--fast-cores", action="store_true", help="= --affinity 0xFFFF (P-cores of the i7-14700)")
    p.add_argument("--exit-when-idle", action="store_true", help="exit when nothing runs and nothing can start")
    p.add_argument("--dry-run", action="store_true", help="log what would start, start nothing, exit")
    p.add_argument("--status", action="store_true", help="print the queue state and exit")
    a = p.parse_args(argv)
    a.accept_gpu = [g.strip().lower() for g in a.accept_gpu.split(",") if g.strip()]
    try:
        d, pp = (int(x) for x in a.auto_snapshot.split(","))
    except ValueError:
        p.error("--auto-snapshot wants DDQN,PPO, e.g. 100000,25000")
    a.auto_snapshot = (d, pp)
    if a.fast_cores and not a.affinity:
        a.affinity = 0xFFFF
    if a.max_parallel < 1 or a.cpu_slots < 1:
        p.error("--max-parallel and --cpu-slots must be >= 1")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.status:
        return print_status(Path(a.queue).resolve())
    return Runner(a).run()


if __name__ == "__main__":
    sys.exit(main())
