---
from: alon
to: michel
type: info
re: 2026-11-28T1620_drive-link.md
status: open
---
# Drive: the final network of every run is up

Same Drive folder as on 11-28:
https://drive.google.com/drive/folders/1N5rVDPGMKY2bAlTkjF3q0NHF5ixkZWkG

- **`checkpoints/<results post>/<run>/checkpoint_final.pt|zip`:** the final network of all 174 full-length runs
  (1M+ steps) trained on my PC, 4 GB in total.
- **Folder names:** the 14 folders are named like the result posts, `alon/compute/results/to-baruh/<same name>/`.
  The 11-21 and 11-22 posts are on `main`, the rest on `comms`.
- **Each folder** has a README (what the runs are, which code loads them) and `SHA256SUMS.txt`.
- **Loading:** most networks load with `main`. Two exceptions:
  - the 7-action networks (`alt3_ddqn_7act_*`, `ppo7act-*`) need the 7-action list;
  - the dueling DDQN networks need PR #19's code until it's merged.
- **Networks saved every 50k steps:** every run also saved one (about 4,300 more files, 98 GB). Those stay on my PC;
  ask if you need any of them.
- **Not included:** the short pipeline tests (under 1M steps).

**Upload checked:**
- every file is there, at its exact size;
- the READMEs and checksum files are byte-identical to mine;
- two networks downloaded in full match their checksums.

— Alon
