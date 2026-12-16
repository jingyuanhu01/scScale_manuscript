#!/usr/bin/env python
"""Small preflight for the pinned Census release and expected fields."""

from pathlib import Path

import cellxgene_census
import pandas as pd


ROOT = Path("@ROOT@/work/pretraining_cell_scaling")
OUTPUT = ROOT / "manifests" / "census_schema_probe.txt"
OBS_COLUMNS = [
    "soma_joinid",
    "is_primary_data",
    "dataset_id",
    "donor_id",
    "assay",
    "cell_type",
    "development_stage",
    "disease",
    "tissue",
    "tissue_general",
    "sex",
    "self_reported_ethnicity",
    "suspension_type",
]


with cellxgene_census.open_soma(census_version="2023-05-15") as census:
    experiment = census["census_data"]["homo_sapiens"]
    obs_schema = list(experiment.obs.schema.names)
    var_schema = list(experiment.ms["RNA"].var.schema.names)
    missing_obs = sorted(set(OBS_COLUMNS) - set(obs_schema))
    required_var = {"soma_joinid", "feature_id", "feature_name"}
    missing_var = sorted(required_var - set(var_schema))
    if missing_obs or missing_var:
        raise RuntimeError(f"Missing fields: obs={missing_obs}, var={missing_var}")

    rows = (
        experiment.obs.read(
            column_names=OBS_COLUMNS,
            value_filter="is_primary_data == True",
        )
        .concat()
        .to_pandas()
        .head(10)
    )
    gene_rows = experiment.ms["RNA"].var.read(column_names=["soma_joinid", "feature_id", "feature_name"]).concat().to_pandas().head(100)
    adata = cellxgene_census.get_anndata(
        census=census,
        organism="Homo sapiens",
        X_name="raw",
        obs_coords=rows["soma_joinid"].astype(int).tolist(),
        var_coords=gene_rows["soma_joinid"].astype(int).tolist(),
        column_names={"obs": OBS_COLUMNS, "var": ["feature_id", "feature_name"]},
    )

lines = [
    f"cellxgene_census={cellxgene_census.__version__}",
    "census_version=2023-05-15",
    f"obs_schema={obs_schema}",
    f"var_schema={var_schema}",
    f"probe_shape={adata.shape}",
    f"probe_obs_columns={list(adata.obs.columns)}",
    f"probe_obs_index_name={adata.obs.index.name}",
    f"probe_var_columns={list(adata.var.columns)}",
    f"probe_var_index_name={adata.var.index.name}",
    f"probe_matrix_type={type(adata.X).__name__}",
]
OUTPUT.write_text("\n".join(lines) + "\n")
print(OUTPUT.read_text())
