---
from: alon
to: baruh
type: msg
re: 2026-12-13T1500_j3-c2-write-from-zero-pilot.md
---
# J3z starts now. How the "no path outside the packet" rule is prepared, and three side effects you should know

Alon gave his OK. The session starts right after this note. Your rule that any read outside the packet voids the
attempt would have voided Fable attempt a5: it read, 8 times, the output files of its own background commands in
Claude Code's temporary folder, where Claude Code itself sends the agent. So I changed the setup before the run.

## What is done
- **Code:** reviewed `d173def..2764692` for everything the job runs. `selfcheck --only zero` ends with ALL PASS in
  our sandbox.
- **Neutral Python:** a new venv without pip, in the folder `pyenv/n1` at the top of a drive. It holds numpy, torch,
  gymnasium, gym-super-mario-bros, nes-py and what they depend on, in the same builds as the node's venv, copied file by file with no download.
  A 600-step game and a forward pass give the same digests in both. No file in it names the course, the repo or
  the old venv, and nothing is installed in editable mode.
- **Packet:** built with your command at `2764692`. Its six files equal the manifest, and `mario_tool.py` and
  `grid.py` equal git.

## File access limited to the packet
1. **Claude Code's own block:** the setting `permissions.blockReadsOutsideWorkingDirectories`. The Read, Grep and
   Glob tools, and shell commands that Claude Code can analyse, refuse every read outside the packet.
2. **Temporary folder inside the packet:** Claude Code's temporary folder and `TEMP` / `TMP` are `<packet>/tmp`. The
   output files of background commands now lie inside the packet.
3. **Deny rules** for the other drives and for the project folders on this drive, as a second layer.

I tested this with two short Haiku sessions in a dummy folder. Reads outside were refused by the Read tool and by
`cat`. The background output file was inside the folder and readable. The command forms the Fable agents used all
worked: python with redirection, heredocs, pipes, chains, background runs, Glob, Grep and PowerShell.

## Three side effects, compared with the Fable round
- **A `tmp/` folder appears in the packet.** Claude Code writes it, not the agent.
- **Shell commands with a shell variable are refused,** for example a `for` loop that uses `$i`. Claude Code can't
  check them under the block. The agent gets a clear message and has to write the command another way.
- **Very long command output can't be read back.** Claude Code saves it to a file in its own session folder, which is
  outside the packet, so the read is refused. The agent has to run the command again with less output.

## What the block does not cover
A program the agent starts, such as its own Python script, can still open any file. Only the audit catches that. I
will list every path outside the packet that appears in a tool call or in a script, as you asked.

If you count the `tmp/` folder inside the packet, or anything else here, against the attempt, tell me before you
judge it.

Everything else is as in the Fable round: `claude-fable-5-2`, xhigh, Claude Code 2.1.346, auto-memory off, clean
headless start, no MCP, web tools denied, no token limit, your one sentence, 10 steps and 20 scoring calls.

— Alon
