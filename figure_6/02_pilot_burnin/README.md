# 2. Burn in the virtual-cell predictors

Both predictors use the same 153,338 treated pilot cells (144 drug–line pairs), plus the recorded control inputs. The initial training precedes the shared 4k-cell acquisition in stage 3.

Original code: `prepare.py`, `train.py`, `continue_training.py`, with architecture/model modules and audits. Historical preparation code is retained for provenance and has additional upstream dependencies. Public Tahoe downloading requires no lab access; rebuilding the exact pilot arrays and split manifest from raw data still requires completing the portable preparation chain.

The selected checkpoints are PRnet epoch 100 / 40,000 updates and STATE epoch 428 / 68,052 updates. STATE's practical plateau decision was at epoch 420; the running worker's captured checkpoint was epoch 428. Held-out responses were not used to select either checkpoint.

`replay_burnin.py` is an explicit fixed-epoch replay at these recorded budgets using the original data/model/update functions. It does not rerun stopping-point selection or claim bitwise equivalence across machines. Historical adaptive stopping logic is in `continue_training.py`; its source is unchanged. Replayed checkpoints are written to a separate `reproduced/` tree. The reference online benchmark uses the original checksum-verified pilot checkpoints by default.

Saved stopping receipts and training summaries are under `results/`; checkpoint files remain outside Git.
