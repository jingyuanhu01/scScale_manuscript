# 03 — Generate representations

Historical upstream stage, not rerun here. The 30 methods and dimensions are listed in `../inputs/methods.tsv`. Existing representations were reused to calculate the bundled information scores; embeddings and model checkpoints are not included.

For batch fits, each native RNA representation was centered separately within participant before scoring. ADT retained its original normalization. The included S15 table contains 2,420 corrected scores (22 method/rank combinations × 110 views). These scores suffice for refitting; changing the scoring definition requires the original representations and data. This repository does not claim to regenerate representations from raw data.
