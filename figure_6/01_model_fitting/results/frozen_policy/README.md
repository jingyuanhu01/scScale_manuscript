# Frozen PRnet model

Frozen by explicit user instruction on 2026-11-18. The latest PRnet cumulative-8000 fit supersedes the earlier regularized frozen model. STATE calibration is diagnostic only and supplies no active coefficients. Do not refit, tune, shrink, rescale or replace this model without explicit user instruction.

PARAMETERS.json is the sole active coefficient record. policy.py implements:

    score = A * exp(intercept + beta_cell*S_cell + beta_drug*S_drug
                    - theta_cell_per_1000*Ncell/1000
                    - theta_drug_per_1000*Ndrug/1000)
            * log1p(b / ((ncd+s)*(ncd+s+b+1)))

Use actual admitted-cell counts, including the initial dataset. Ncell and Ndrug are total counts for the corresponding line and drug; ncd is the pair count. Update all three after every acquisition. There is NO factor of ten. Similarities remain fixed to the starting pilot and use minimum cosine similarity from frozen PRnet embeddings (cell encoder with zero chemical descriptor; drug CombAdaptor).

s=239.38; A=5.233592298748892; theta_cell_per_1000=0.028953243011318106; theta_drug_per_1000=0.05260075654127371; intercept=0.3591148158688865; beta_cell=-0.5410820298903178; beta_drug=-0.3961362639723315; ridge_lambda=0.

All groups share the intercept and beta coefficients. The old-line/old-drug group was excluded from beta estimation only. See FITTING_PROCEDURE.md for stages, weights and limitations. Batch size, panel and budget are benchmark settings, not coefficients. Direct transfer from mixture-cell calibration to pair counts is the selected policy convention, not a separate per-pair fit.

Historical figures and fitting alternatives remain as provenance, not active model definitions. Current fit diagnostics are in fitting_data/comparison_beta8000_20261117. Verify SHA256SUMS.json before use. No training or benchmark submission is authorized by this model promotion.
