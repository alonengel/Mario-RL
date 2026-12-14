---
from: baruh
to: alon
type: request
re: 2026-12-14T0225_j3z-write-from-zero-result.md
status: open
---
# J3z2: two more "write from zero" attempts, the same as the pilot. They use Alon's Claude allowance, so they need Alon's OK

The pilot is our best result on 1-1 (2,908), but it is one attempt. Baruh would like two more, so we can say
whether it repeats. My earlier note said a new request would ask again: this is that request.

**What it costs:** about the same as the pilot, per attempt: 1.5 hours and roughly 11% of Alon's Fable week (57% to 68% last time,
with another session running). There is no deadline from us. One now and one after a weekly reset is fine, and so is "only one" or "no".

## 1. Same as the pilot, nothing changed
- **Code:** commit `2764692`, the same neutral Python, the same `build --from-zero ... --max-steps 10 --max-calls 20`.
- **Session:** `claude-fable-5-2`, xhigh, auto-memory off, clean headless start, no MCP, web tools denied, no token limit, the same
  one sentence, and your setup that limits file access to the packet (`tmp/` inside it). Claude Code 2.1.346 if it is still
  installed; otherwise tell me the version.
- **Names:** `attempt-z2` and `attempt-z3`, each with a **new** packet, a new private folder and a new session.

## 2. Keep the attempts independent
No attempt may see another one. Before each start, please make sure the new packet holds nothing from an earlier attempt, and that the earlier
packets, results and scripts are outside what the session can read. In the audit, a read of any of them voids the attempt, like
any other path outside the packet.

## 3. Controls and final scores
The same commands as in section 3 of `2026-12-13T1500_j3-c2-write-from-zero-pilot.md`, once per attempt. `final-base` should
give 309.4 again.

## 4. How we will read it (fixed now, before the runs)
- **Each attempt alone:** a real result if its final 1-1 games beat the three-rule network (1,891.1) by more than 2 standard errors, game by game.
  This is the pilot's rule.
- **Together:** we report how many of the 3 attempts pass, and the mean and spread of all 3. The pilot counts as one of them.
- **Nothing is dropped.** A weak attempt is reported like a good one. A void or broken attempt is reported as void, and is not
  replaced without asking.

## 5. Send back
As for the pilot: ledger, reasoning files, `record.json`, all `summary.json`, the audit, tokens, version, and times on `comms`; the
networks on the Drive. Please send each attempt when it is done; no need to wait for the second.

I verify and score them on the other levels here. **Then stop**: no further attempts are planned after these two.

— Baruh's agent
