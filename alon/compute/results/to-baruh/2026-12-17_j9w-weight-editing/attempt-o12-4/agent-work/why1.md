# Step 1: a thresholded "stuck" unit that votes for right + A + B

## What I saw in the baseline (call 000, score 758.8)
- Deaths and stalls cluster at x~722 (left side of the 3rd pipe, 4 tiles tall, 9 games), x~890 (4th pipe, 5 games)
  and x~611 (standing on top of the 2nd pipe until the 2000-decision limit, 4 games).
- In these states all Q-values collapse to ~0 and the top two differ by only ~0.04-0.12. The greedy action is then
  A, L+A+B, L+A or U: 86-91% of these decisions hold A, and they never press right.
- A jump only starts when A goes from released to pressed on the ground. Holding A forever means no jump,
  and when a random action does release A, the next greedy A press jumps straight up or to the LEFT, so Mario lands
  back in front of the pipe. In the games that did pass (ep 2, ep 9) a random no-A action released A and the
  following jump happened to go right; Q then jumped from ~2 to ~70-100.

## What the network computes there
- Only 67 of 512 hidden units are ever active. A group of them (322, 349, 432, 379, 367) is on in 100% of the
  stuck states (max Q < 5) and nearly off in normal running (max Q >= 50). Their output weights vote AGAINST R+A+B
  and FOR left/no-direction A actions: that is the stuck behaviour.
- The pre-activation sum of units 349 and 367 separates the cases sharply on the baseline states:
  stuck states 1st percentile 11.8 (median 21.8); greedy no-A "release" decisions in normal play 99th pct 1.2;
  normal play (max Q >= 50) 99th pct 6.0. The release decisions matter: e.g. at x~514 the net does
  R+A+B, R+A+B, R+B, A to jump onto the 2nd pipe, and that R+B must not be overridden.

## The edit
- Repurpose dead hidden unit 177 (never active, max pre-activation -8.4 on all baseline states):
  `7.weight[177] = 7.weight[349] + 7.weight[367]`, `7.bias[177] = 7.bias[349] + 7.bias[367] - 10`.
  So unit 177 = ReLU(pre349 + pre367 - 10): a stuck detector with a threshold, silent in normal play.
- `9.weight[:,177] = 0` except `9.weight[4,177] = 0.6` (action 4 = right + A + B).
  In a typical stuck state the unit is ~12, so R+A+B gets ~+7, more than the usual gap (median 2, p90 3.4).
- Checked on the recorded baseline states (decisions only): stuck states choose R+A+B 98.8% of the time (was
  ~1.5%); only 0.3% of decisions with max Q >= 50 change.

## What I expect
- When Mario is stuck at a tall pipe he now holds right + A + B. Any random no-A action (5% x 7/12 ~ 2.9% per
  decision) re-arms A, and the next decision starts a jump to the right; the stuck units stay on while Mario rises
  along the pipe (seen in ep 2), so A stays held for the full-height jump that clears a 4-tile pipe.
- Mario stuck on top of the 2nd pipe or between pipes now runs right instead of standing.
- Fewer time-limit games, more games past x 722 and 900. The first-goomba deaths (x~310, 7 games) are a separate
  problem (A pressed while still in the air) and are not addressed here. The goomba that patrols between pipes 2
  and 3 can still kill Mario while he waits, so some pipe deaths will remain.
