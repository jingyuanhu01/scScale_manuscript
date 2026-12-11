# 3. Online acquisition, training and evaluation

Main source: `identity_holdout_restart_20261122`, the version matching the manuscript. Its final MANIFEST overrides the earlier draft protocol's 3,250-cell proposal: 750 alignment cells were added, making the shared prefix exactly 4,000 cells. All 500,000 added cells count toward the budget.

- Initial state: frozen stage-1 policy and stage-2 PRnet/STATE model + optimizer + RNG checkpoints.
- Shared initial acquisition: 4,000 cells; remaining method-selected plan: 496,000 cells.
- Batches: 1,000–5,000 cells, at least 250 per included pair; 80 updates per 1,000 cells.
- Arms: PRnet/STATE × Random/IMS/BADGE/frozen IterPert × seeds 0–2.
- Full evaluation panel: 4,136 measured pairs. Preserve control roles, identity exclusions and exact UID partitions.

`run_restart.py` is the training driver; runtime and sampler modules hold the scientific implementation. Plotting scripts generate B, C, D/E, F, G and H from retained summaries/checkpoints. `render_panel_g.py` renders original DEG precision from saved summaries; `panel_g_original.py` retains the costly original recomputation logic, whose dense per-cell prediction inputs were deliberately left on scratch.

Use `scripts/run.py online` only in a fresh materialized workspace. Use `scripts/run.py figures` in a reference workspace to render retained results. The root README gives commands. No scheduler, retry controller, or cleanup script is included in the runnable interface.

The later zero-warm-up / observed-only experiment remains separate under `variants/no_warmup/` and in its own durable archive.
