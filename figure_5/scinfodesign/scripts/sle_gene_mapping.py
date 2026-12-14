"""Exact symbol/official HGNC-to-Ensembl mapping; never fuzzy gene matching."""
import numpy as np
import pandas as pd


def resolve_genes(var, genes, hgnc_path):
    hgnc = pd.read_csv(hgnc_path, sep="\t", dtype=str, keep_default_na=False)
    required = {"symbol", "prev_symbol", "alias_symbol", "ensembl_gene_id", "hgnc_id"}
    if not required.issubset(hgnc.columns):
        raise ValueError("HGNC reference is missing required columns")
    lookup = {kind: {} for kind in ("symbol", "prev_symbol", "alias_symbol")}
    for row in hgnc.itertuples(index=False):
        for kind in lookup:
            for symbol in getattr(row, kind).split("|"):
                if symbol:
                    lookup[kind].setdefault(symbol, []).append(row)
    symbols = var.feature_name.astype(str).to_numpy()
    ids = np.asarray(var.index.astype(str))
    stable = np.asarray([x.split(".")[0] for x in ids])
    rows = []
    for gene in genes:
        direct = np.flatnonzero(symbols == gene)
        chosen, status, hgnc_id = None, "unmapped", ""
        if len(direct) == 1:
            chosen, status = int(direct[0]), "exact_raw_symbol"
        elif len(direct) > 1:
            status = "ambiguous_raw_symbol"
        else:
            for kind in lookup:
                candidates = lookup[kind].get(gene, [])
                if not candidates:
                    continue
                if len({r.hgnc_id for r in candidates}) != 1:
                    status = "ambiguous_HGNC_"+kind
                    break
                record = candidates[0]
                hits = np.flatnonzero(stable == record.ensembl_gene_id) if record.ensembl_gene_id else np.array([], int)
                hgnc_id = record.hgnc_id
                if len(hits) == 1:
                    chosen, status = int(hits[0]), "HGNC_"+kind+"_stable_Ensembl"
                else:
                    status = "HGNC_gene_absent_in_matrix" if len(hits) == 0 else "ambiguous_Ensembl"
                break
        rows.append({"gene": gene, "available_in_public_raw_counts": chosen is not None,
            "raw_index": chosen, "raw_ensembl_id": ids[chosen] if chosen is not None else "",
            "raw_symbol": symbols[chosen] if chosen is not None else "", "mapping_status": status,
            "hgnc_id": hgnc_id})
    result = pd.DataFrame(rows)
    mapped = result.loc[result.available_in_public_raw_counts]
    if mapped.raw_index.duplicated().any():
        raise ValueError("multiple endpoint genes resolve to the same matrix feature; review mapping")
    return result


def effect_summary(de):
    from run_sle_step9_one_time_validation import bh_adjust
    de = de.copy()
    de["selected_FDR"] = bh_adjust(de.selected_p.to_numpy(float))
    de["full_FDR"] = bh_adjust(de.full_p.to_numpy(float))
    valid = np.isfinite(de.selected_effect) & np.isfinite(de.full_effect)
    original_valid = np.isfinite(de.selected_effect) & np.isfinite(de.original_paper_logFC)
    de["selected_full_same_sign"] = np.where(valid, np.sign(de.selected_effect)==np.sign(de.full_effect), np.nan)
    de["selected_original_same_sign"] = np.where(original_valid, np.sign(de.selected_effect)==np.sign(de.original_paper_logFC), np.nan)
    # Recall is relative to ALL full-data discoveries. A selected-design
    # missing estimate is not recovered; only sign agreement is paired-only.
    full_sig = np.isfinite(de.full_effect) & de.full_FDR.le(.05)
    return de, {"tested_frozen_entries": len(de), "valid_paired_entries": int(valid.sum()),
        "missing_paired_entries": int((~valid).sum()),
        "effect_correlation_selected_vs_full": float(de.loc[valid, ["selected_effect", "full_effect"]].corr().iloc[0, 1]),
        "sign_concordance_selected_vs_full": float(de.loc[valid, "selected_full_same_sign"].mean()),
        "sign_concordance_selected_vs_original": float(de.loc[original_valid, "selected_original_same_sign"].mean()),
        "full_FDR05_discoveries": int(de.full_FDR.le(.05).sum()),
        "selected_FDR05_discoveries": int(de.selected_FDR.le(.05).sum()),
        "FDR05_recall_of_full": float((full_sig & de.selected_FDR.le(.05)).sum()/full_sig.sum()) if full_sig.any() else np.nan}
