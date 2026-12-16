# Acquisition-law coefficients

`coefficients.json` contains the fitted coefficients shared by the PRnet and STATE acquisition policies.

`log(C / A) = intercept - theta_cell_per_1000 * Nc / 1000 - theta_drug_per_1000 * Nd / 1000 + beta_cell * Sc + beta_drug * Sd`

`Nc`, `Nd` are sampled cell counts; `Sc`, `Sd` are the fixed minimum cosine similarities to pilot identities. For pair count `n` and proposed batch size `b`, predicted gain is `C * log(1 + b / ((n + s) * (n + s + b + 1)))`.

The fit is reproduced by `python rebuild.py fit --work PATH`.
