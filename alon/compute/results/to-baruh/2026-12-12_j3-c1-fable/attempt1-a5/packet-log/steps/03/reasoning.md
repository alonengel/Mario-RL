# Step 3 — finish the "landing after a pipe" fix and add a stall breaker

Built on the step-2 network (score 1431.5; step 1: 1412.9; baseline 1149.2).

## What step 2 did (call 002)
* Unit 418 (calm zone 75–100 px before pipe 2) worked: stalls at the foot of pipe 2 went from 9 games to 2, and
  with that Mario's screen column stays at 38 in most games (a stall shifts it by ~2 columns and mistimes every
  later screen-based trigger).
* Unit 285 (calm zone after a pit) worked: deaths at the goomba pair near x 1505 went from 10 to 5.
* Unit 76 (calm zone on / just after a tall pipe) kept A released on the pipe top and during the drop, as planned.
  But 3 games (episodes 8, 13, 23) still died at x 686–704: they made a (random or weak) jump from the top of
  pipe 2, so they came down ~15 px further right than a plain drop, **after the calm zone had ended**, and there
  pressed A one decision before touching the ground (Q1-Q0 = +0.0, +0.3, +2.8). On the ground the network then
  asked for the jump with +6 … +22, but A was already held.
* New deaths further on (koopa at x ~1650, goombas at ~1780 and ~2010) are games that used to die earlier.
  One game stood 1650 decisions in the hollow between the first two staircases (time limit).

## Edit 1 — unit 76 gets one more input: channel 60, grid row 5, **col 0**, weight 2.8
ch60[5,0] fires (0.6–0.9) when the left edge of a tall pipe is at picture columns ~15–20, i.e. Mario is 55–70 px
past the pipe's left edge: exactly where the late landers press too early. The unit's output weight stays -2.0,
so the extra contribution there is about -3.5 … -4.5.
Why this weight: checked by hand on the recorded frames —
* late landers: the early press flips to "stay" (ep 8: +2.79 -> -1.30, ep 13: +0.33 -> -3.27, ep 23: +0.01 -> -4.08)
  and the jump on the ground one decision later survives (+19.8, +2.7, +14.7);
* games that drop off normally and jump at once (the routine that carries Mario onto pipe 3) keep their jump and
  their hold: ep 5: +7.1/+6.3/+4.6/+1.6 -> +4.1/+2.5/+1.0/+1.0.
  I first tried to add ch22[5,0] as well; it reaches further (columns 9–17) and would have cut exactly this hold
  (+1.6 -> -1.3 at the 4th decision of the jump), so I left it out.

## Edit 2 — unit 319 (was dead): stall breaker
When Mario stands at the foot of a pipe with A held, the network keeps answering "jump" (Q1-Q0 = +0.2 … +1.5)
for 20–100 decisions; nothing happens because A must be released first, and only a random action frees him.
Meanwhile goombas walk back into him (ep 14 died that way) and his screen column shifts.
The picture is almost static in this state, except for Mario's walking animation.
ch25[6,3] and ch8[5,4] are 0 in all 5506 recorded frames in which Mario moves and positive only while he walks
on the spot against a wall; their sum flickers with the animation (about 1.3–2.2 in the troughs, 2.8–3.8 at the
peaks, every 3–4 decisions) and is exactly 0 as soon as he leaves the ground.
unit 319 = relu(ch25[6,3] + ch8[5,4] - 2.6), output -20 x activation.
So at the animation peaks A is released for one decision, on the next decision the network presses again and
the jump starts; in the air the unit is 0 and the network's own hold (positive next to pipes) continues.
The threshold 2.6 is above the trough level of every recorded stall (highest trough 2.6 at one stall), so the unit
cannot pin A released for good. It reaches about half of the recorded pipe stalls (those with Mario at screen
column 37–38); it does nothing at pipe 1 and on the stairs, where these two features stay below 2.6.

## What I expect
* The 3 deaths at x 686–704 disappear (those games then meet the later obstacles).
* Stalls at pipes 3 and 4 that are caught end after a few decisions instead of ~40.
* Score up by roughly 50–100; as before single games move by chance, so I will check in the trace:
  (1) no A press in the decision before landing behind pipe 2, (2) stall lengths at x 722 and 898.
* Risk: after a forced release at the foot of a 4-block pipe the following jump needs A for ~8 decisions; if the
  network lets go earlier Mario falls back and tries again at the next peak.
