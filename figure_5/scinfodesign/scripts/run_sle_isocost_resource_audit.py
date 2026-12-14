#!/usr/bin/env python3
"""Resource-only preflight for a candidate five-arm, same-planned-budget SLE study.

Does not thin counts, calculate biological outcomes, fit models, or modify output185.
The depth-rich endpoint is explicitly provisional: a frozen MODEL cap, not an
observed maximum raw-read depth. A completed audit is not permission to run a
strict realized-isocost comparison when cells/depths cannot be realized.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "scinfodesign/outputs/185_sle_retrospective_256_rebuild"
BRIDGE = ROOT / "case2_sle_case_level_20260909T151030Z/case_level/partial_pooling_michaelis_menten_summary.json"
DEFAULT_H5AD = ROOT / "scinfodesign/data/sle_science2022/sle_science2022_cellxgene.h5ad"
DEFAULT_OUT = ROOT / "scinfodesign/outputs/194_sle_isocost_resource_audit"
QUOTA_SEED = "sle-isocost-resource-audit-v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(text):
    # Exact algorithm in the frozen step4/evaluation source.
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def literal_constant(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing literal constant {name}: {path}")


def umi_from_reads(reads, uinf, k):
    if not math.isfinite(reads) or reads < 0 or uinf <= 0 or k <= 0:
        raise ValueError("Invalid bridge input")
    return uinf * reads / (k + reads)


def reads_from_umi(umi, uinf, k):
    if not math.isfinite(umi) or not 0 <= umi < uinf or k <= 0:
        raise ValueError("Central bridge cannot invert UMI >= U_infinity; do not clip")
    return k * umi / (uinf - umi)


def allocate_cells(total, capacities):
    """Integer capped-equal quotas, without using disease or expression outcomes.

    Same donor hash tie order for every total gives nested quotas. Donors that
    saturate keep all their cells; remaining quotas go to donors with capacity.
    This is a new, explicit comparator allocation rule, not the old Optimal rule.
    """
    if not isinstance(total, int) or not len(capacities) <= total <= sum(capacities.values()):
        raise ValueError("Total outside feasible range with at least one cell/donor")
    if any(not isinstance(n, int) or n < 1 for n in capacities.values()):
        raise ValueError("Capacities must be positive integers")
    lo, hi = 0, max(capacities.values()) + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sum(min(c, mid) for c in capacities.values()) <= total:
            lo = mid
        else:
            hi = mid
    quotas = {d: min(c, lo) for d, c in capacities.items()}
    eligible = sorted((d for d, c in capacities.items() if c > lo),
                      key=lambda d: (stable_hash(f"{QUOTA_SEED}|{d}"), d))
    for donor in eligible[:total - sum(quotas.values())]:
        quotas[donor] += 1
    assert sum(quotas.values()) == total
    return quotas


def make_designs(selected, capacities, uinf, k, umax):
    budget = selected["total_raw_GEX_read_pairs"]
    rmax = reads_from_umi(umax, uinf, k)
    nmin, nmax = math.floor(budget / rmax), sum(capacities.values())
    if not len(capacities) <= nmin < nmax:
        raise ValueError("Frozen model depth cap does not define a feasible cell range")
    # Arithmetic thirds, rounded half up, fixed before comparator outcomes exist.
    mid1 = nmin + (nmax - nmin + 1) // 3
    mid2 = nmin + (2 * (nmax - nmin) + 1) // 3
    s = int(selected["S_cells_per_donor"])
    definitions = [
        ("Optimal_frozen", "原 Optimal（不改动）", len(capacities) * s,
         selected["R_raw_GEX_read_pairs_per_cell"], {d: min(c, s) for d, c in capacities.items()}),
        ("Cells_max", "细胞数最大", nmax, budget / nmax, allocate_cells(nmax, capacities)),
        ("Depth_cap_candidate", "高深度端点候选（模型上限）", nmin, rmax, allocate_cells(nmin, capacities)),
        ("Intermediate_1", "中间档 1", mid1, budget / mid1, allocate_cells(mid1, capacities)),
        ("Intermediate_2", "中间档 2", mid2, budget / mid2, allocate_cells(mid2, capacities)),
    ]
    designs = []
    for name, label, planned_n, reads, quotas in definitions:
        designs.append({
            "design_id": name, "label_zh": label, "planned_total_cells": planned_n,
            "target_reads_per_cell": reads, "target_UMI_per_cell": umi_from_reads(reads, uinf, k),
            "quotas": quotas,
        })
    return designs


def read_obs_column(obs, name):
    import h5py
    import numpy as np
    node = obs[name]
    if isinstance(node, h5py.Group):
        codes = node["codes"][:]
        categories = node["categories"][:]
        categories = np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in categories], dtype=object)
        if np.any(codes < 0):
            raise ValueError(f"Missing resource metadata in {name}")
        return categories[codes]
    values = node[:]
    return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values], dtype=object)


def sum_csr_rows(data, indptr):
    """Float64 row totals including empty rows; no normalization/feature selection."""
    import numpy as np
    cumulative = np.empty(len(data) + 1, dtype=np.float64)
    cumulative[0] = 0
    np.cumsum(data, dtype=np.float64, out=cumulative[1:])
    return cumulative[indptr[1:]] - cumulative[indptr[:-1]]


def scan_resources(h5ad, chunk_rows=10000):
    import h5py
    import numpy as np
    with h5py.File(h5ad, "r") as handle:
        obs = handle["obs"]
        donor = read_obs_column(obs, "donor_id")
        state = read_obs_column(obs, "disease_state")
        cell = read_obs_column(obs, obs.attrs["_index"])
        raw = handle["raw/X"]
        if raw.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Resource scanner requires raw.X in CSR format")
        ptr = raw["indptr"][:]
        nrows = int(raw.attrs["shape"][0])
        if len(donor) != nrows or len(cell) != nrows or len(ptr) != nrows + 1:
            raise ValueError("Raw/obs dimensions mismatch")
        totals = np.zeros(nrows, dtype=np.float64)
        for start in range(0, nrows, chunk_rows):
            stop = min(start + chunk_rows, nrows)
            offset = ptr[start]
            values = raw["data"][offset:ptr[stop]]
            if np.any(~np.isfinite(values)) or np.any(values < 0) or np.any(values != np.rint(values)):
                raise ValueError("raw.X is not valid nonnegative integer UMI counts")
            totals[start:stop] = sum_csr_rows(values, ptr[start:stop + 1] - offset)
            if start % 200000 == 0:
                print(f"Resource-only raw UMI scan: {stop:,}/{nrows:,} cells", flush=True)
    return donor, state, cell, totals


def depth_preflight(target_u, available_u, n):
    if n < 1 or available_u <= 0 or target_u <= 0:
        raise ValueError("Positive cells and UMI depth required")
    probability = min(1.0, target_u / available_u)
    return {"available_full_mean_UMI_selected_cells": available_u,
            "expected_thinning_probability": probability,
            "expected_achieved_mean_UMI": min(target_u, available_u),
            "expected_missing_UMI": n * max(0.0, target_u - available_u),
            "under_depth": available_u < target_u - 1e-8}


def audit_designs(designs, target, donor, state, cell, totals, seed, old_resources):
    import numpy as np
    by_design = {d["design_id"]: [] for d in designs}
    full_rows = []
    optimal_full_depth_error = []
    for meta in target:
        d = meta["donor_id"]
        raw_rows = np.flatnonzero((donor == d) & (state == meta["primary_state"]))
        expected_n = int(meta["n_primary_cells"])
        if len(raw_rows) != expected_n:
            raise ValueError(f"Donor capacity mismatch: {d}")
        order = sorted(raw_rows.tolist(), key=lambda r: (stable_hash(f"{seed}|{d}|{cell[r]}"), str(cell[r])))
        ordered_rows = np.asarray(order, dtype=np.int64)
        libraries = totals[ordered_rows]
        if np.any(libraries <= 0):
            raise ValueError(f"Zero-library target cells: {d}; no silent QC changes allowed")
        mean = float(libraries.mean())
        if not math.isclose(mean, float(meta["mean_raw_umi_per_cell"]), abs_tol=1e-7, rel_tol=1e-10):
            raise ValueError(f"Full UMI mean does not match frozen donor manifest: {d}")
        prefix = np.cumsum(libraries, dtype=np.float64)
        full_rows.append({"donor_id": d, "cells": expected_n, "mean_full_UMI": mean,
                          "total_full_UMI": float(prefix[-1])})
        for design in designs:
            name = design["design_id"]
            n = design["quotas"][d]
            available = float(prefix[n - 1] / n)
            row = {"design_id": name, "donor_id": d, "available_cells": expected_n,
                   "selected_cells": n, "at_available_cell_capacity": n == expected_n,
                   "target_reads_per_cell": design["target_reads_per_cell"],
                   "target_UMI_per_cell": design["target_UMI_per_cell"],
                   **depth_preflight(design["target_UMI_per_cell"], available, n),
                   "selected_raw_rows_sha256": hashlib.sha256(ordered_rows[:n].astype("<i8").tobytes()).hexdigest()}
            by_design[name].append(row)
            if name == "Optimal_frozen":
                old = old_resources[d]
                if n != int(old["cells"]):
                    raise ValueError(f"Frozen Optimal cell reconstruction mismatch: {d}")
                error = abs(available - float(old["full_mean_UMI_selected_cells"]))
                optimal_full_depth_error.append(error)
                if error > 1e-7:
                    raise ValueError(f"Frozen Optimal selected-cell UMI reconstruction mismatch: {d}")
    return by_design, full_rows, max(optimal_full_depth_error)


def report_text(summary, designs, refs):
    b = summary["planned_budget_raw_GEX_read_pairs"]
    lines = [
        "# SLE 同预算对照：第一步资源审计", "",
        "状态：资源审计完成；五组为候选设计，尚未形成可直接执行的严格同实际资源比较。",
        "没有重新优化、没有降采样表达矩阵、没有计算五组生物恢复结果，也没有改动 output185。", "",
        f"固定范围：256 位 eligible donor（包含原 78 位 pilot），保留原 primary_state。预算 B = {b:,.6f} raw GEX read pairs（约 12.615 亿）。",
        "这是测序 read-pair 资源预算，不是包含建库、捕获等费用的货币成本；不另加既有 pilot 支出。",
        "现有 Optimal 是在 RI 约束下最小化预算的设计，并未证明它在这个预算下使生物 NRMSE 最小。", "",
        "## 五组候选设计", "",
        "| 设计 | 计划总细胞数 | 可选总细胞数 | 目标 raw read pairs/cell | 目标 UMI/cell | 深度不足 donor 数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in designs:
        lines.append(f"| {row['label_zh']} | {row['planned_total_cells']:,} | {row['selected_total_cells']:,} | "
                     f"{row['target_reads_per_cell']:,.3f} | {row['target_UMI_per_cell']:,.3f} | {row['under_depth_donors']} |")
    lines += ["", "上述深度不足数来自对应设计实际选定细胞的原始全基因 UMI 均值，不是用全 donor 均值近似。",
              "可选总细胞数是资源清点结果；本步没有生成新的降采样数据。", "",
              "## 端点与中间档怎样确定", "",
              "- 细胞数最大：使用所有合格 donor 的可用细胞，总计 1,208,030；不是用细胞数中位数 4,013.5 乘 donor 数。",
              "- 高深度端点候选：沿用 output185 冻结源码的 U_MAX，经已有中央 reads–UMI 曲线映射。这个值仅是模型计算域上限，不能称为 Full 的最大真实 reads。",
              "- 中间档：在高深度候选对应总细胞数与最大总细胞数之间，取算术 1/3、2/3 位置并四舍五入；深度由 R=B/N 唯一确定。不根据生物结果挑选或挪动。",
              "- 对照组按 donor 尽量均衡分配整数细胞数，容量不足的 donor 保留全部，余额分配到有容量的 donor；相同哈希顺序决定余数。每组保留全部 256 位 donor。",
              "- 原 Optimal 保持每位 donor 目标 1,465 个细胞、不重分配不足部分。该历史规则与对照的容量感知分配不同，必须披露，不能把差异完全归因于 RMT。",
              "- 细胞排序复用原 cell_order_seed 和哈希规则，按 donor 无放回嵌套取前 n 个；不依据基因信号或细胞 UMI 丰富程度挑选细胞。", "",
              "## 深度来源与限制", "",
              "中央校准：U(R)=U∞ R/(K+R)，反函数 R(U)=K U/(U∞−U)。这不是直接测得每位 donor 的 raw reads。",
              "Full 只有逐细胞原始 UMI counts 与单独的 8-library 校准；本审计输入没有覆盖这 256 位 donor 的真实 raw-read 总量。", "",
              "| 参考量（不是可互换定义） | UMI/cell | 中央曲线映射 read pairs/cell |",
              "|---|---:|---:|"]
    for ref in refs:
        value = ref["central_bridge_equivalent_reads_per_cell"]
        rendered = f"{value:,.3f}" if value is not None else "不可反解"
        lines.append(f"| {ref['reference_zh']} | {ref['UMI_per_cell']:,.3f} | {rendered} |")
    lines += ["", "Full 逐 donor 均值的中位数也不等于最大深度。模型上限、典型 Full 深度、实际 raw-read 上限三者不能混用。",
              "若 UMI≥U∞，中央曲线反函数不存在；本脚本明确标记，不截断后制造 reads 数值。", "",
              "## 预算与可行性结论", ""]
    opt = next(d for d in designs if d["design_id"] == "Optimal_frozen")
    deep = next(d for d in designs if d["design_id"] == "Depth_cap_candidate")
    lines += [
        f"1. 原 Optimal 有 {opt['cell_shortfall_donors']} 位 donor 细胞不足，目标 {opt['planned_total_cells']:,} 个、实际可选 {opt['selected_total_cells']:,} 个，缺 {opt['missing_cells_vs_plan']:,} 个。",
        f"   仅修正细胞容量、仍按目标 R 记账：N可选×R={opt['capacity_only_planned_raw_read_pairs']:,.3f}，比 B 少 {100*(1-opt['capacity_only_budget_fraction']):.4f}%。这不是实际测序用量。",
        f"2. 原 Optimal 还有 {opt['under_depth_donors']} 位 donor 的选定细胞均值低于目标 UMI；高深度候选有 {deep['under_depth_donors']} 位。不能通过无放回/二项下采样补出缺失分子。",
        f"3. 高深度候选为保持模型上限并不超预算，总细胞数向下取整，留下 {deep['unspent_planned_raw_read_pairs']:,.3f} read pairs（{100*deep['unspent_planned_raw_read_pairs']/b:.6f}%）；因此连计划值也只是近似等预算。其他三个新对照的 N×R=B。",
        "4. 预期 UMI 缺口、预期 thinning probability 已逐 donor 列出；它们不是新的随机抽样结果。reads/UMI 的换算不意味着 UMI thinning 等价于重跑 FASTQ 下采样。",
        "5. 严格同实际 raw-read cost 未得到证实；所有组的 actual_raw_read_cost_measured 均为 false。Full 作为生物参照，不能由中央曲线虚构其真实成本。", "",
        "## 下一步需确定的执行口径（本步没有擅自修改）", "",
        "- 如保留历史 Optimal：可做“相同计划 reads 预算、容量与深度缺口透明报告”的回顾性对照；不得写成同实际成本，也不能把高深度组缺分子的失败解释成策略本身较差。",
        "- 如要求严格匹配可实现资源：先在共同可实现范围重定设计及预算/分配规则，或补充足够深的数据。任何 donor 删除、Optimal 重分配、深度端点重定义都应先明确，再计算生物结果。",
        "- 后续生物评价另行锁定：疾病效应 NRMSE 为拟议主指标（越小越好），7 项 SLE 效应和基因发现恢复为次指标，RI 为机制指标；不以 RI 单独宣布自己胜出。基因/对比集合由固定 Full 参考定义，不能只保留某个方法能估计的项。",
        "- 本次深度审计对应原冻结细胞顺序的一个 realization；多次细胞抽样时仍需逐重复重新核查资源实现程度。包含 pilot donor、与 Full 同研究内回顾性比较的局限不变。", "",
        "## 文件", "",
        "- `FIVE_DESIGN_CANDIDATES.csv`：候选设计、预算算术、资源缺口汇总。",
        "- `DONOR_RESOURCE_PREFLIGHT.csv`：5×256 行配额、选定细胞可用 UMI、缺口及细胞行号校验。",
        "- `FULL_DONOR_RESOURCES.csv` / `DEPTH_REFERENCE_AUDIT.csv`：资源上限及深度定义追溯。",
        "- `AUDIT_PROTOCOL.json` / `AUDIT_SUMMARY.json`：候选规则、输入校验、完成状态和执行限制。",
        "- `source_snapshot/` / `RUN_COMMAND.txt` / `CHECKSUMS.sha256`：复现脚本与校验。", "",
        "所有新文件独立保存；本审计不是未来实验的正式预注册，也不声称之前从未看过已有 Optimal 的结果。", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.outdir.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit directory: {args.outdir}")
    paths = {
        "design": BASE / "planning/READS_AWARE_OPTIMUM.json",
        "target_donors": BASE / "planning/TARGET_DONORS.csv",
        "execution_lock": BASE / "evaluation/STEP9_EXECUTION_LOCK.json",
        "old_realization_resources": BASE / "evaluation/DATASET_REALIZATION_BY_DONOR.csv",
        "frozen_model_source": BASE / "source_snapshot/run_sle_step6_dual_optimization.py",
        "bridge": BRIDGE,
    }
    hashes_before = {name: sha256(path) for name, path in paths.items()}
    plan = json.loads(paths["design"].read_text())
    selected = plan["selected_design"]
    lock = json.loads(paths["execution_lock"].read_text())
    calibration = json.loads(BRIDGE.read_text())
    if hashes_before["design"] != lock["input_checksums"]["design"]:
        raise ValueError("Historical design checksum mismatch")
    if hashes_before["bridge"] != plan["input_checksums"]["bridge"]:
        raise ValueError("Historical bridge checksum mismatch")
    target = read_csv(paths["target_donors"])
    target.sort(key=lambda r: r["donor_id"])
    capacities = {r["donor_id"]: int(r["n_primary_cells"]) for r in target}
    if len(target) != 256 or len(capacities) != 256 or selected["target_donors_M"] != 256:
        raise ValueError("This audit is scoped to the frozen 256-donor study")
    pilot_n = sum(r["role"] == "pilot" for r in target)
    if pilot_n != 78:
        raise ValueError("Frozen pilot scope mismatch")
    uinf = plan["central_bridge"]["u_infinity"]
    k = plan["central_bridge"]["k_half_reads_per_cell"]
    if uinf != calibration["u_infinity"]["case_estimate"] or k != calibration["k_half_reads_per_cell"]["case_estimate"]:
        raise ValueError("Bridge parameters mismatch")
    umax = literal_constant(paths["frozen_model_source"], "U_MAX")
    budget = selected["total_raw_GEX_read_pairs"]
    assert math.isclose(budget, len(target)*selected["S_cells_per_donor"]*selected["R_raw_GEX_read_pairs_per_cell"], rel_tol=1e-12)
    designs = make_designs(selected, capacities, uinf, k, umax)
    # Read only historical RESOURCE fields, never the biological effect outputs.
    resource_fields = ["donor_id", "cells", "full_mean_UMI_selected_cells"]
    old = {r["donor_id"]: {f: r[f] for f in resource_fields}
           for r in read_csv(paths["old_realization_resources"]) if r["dataset_id"] == "D_PRIMARY_SELECTED"}
    if set(old) != set(capacities):
        raise ValueError("Historical resource donor scope mismatch")
    stat_before = args.h5ad.stat()
    donor, state, cell, totals = scan_resources(args.h5ad)
    preflight, full, reconstruction_error = audit_designs(
        designs, target, donor, state, cell, totals, lock["cell_order_seed"], old)
    print("Exact frozen-cell-order reconstruction complete; assembling resource tables.", flush=True)
    rows = []
    for design in designs:
        quotas = design["quotas"]
        n = sum(quotas.values())
        records = preflight[design["design_id"]]
        planned_cost = design["planned_total_cells"] * design["target_reads_per_cell"]
        capacity_cost = n * design["target_reads_per_cell"]
        row = {key: value for key, value in design.items() if key != "quotas"}
        row.update({
            "status": "CANDIDATE_ONLY_NOT_EXECUTION_LOCKED", "donors": len(target),
            "selected_total_cells": n, "selected_mean_cells_per_donor": n / len(target),
            "selected_min_cells_per_donor": min(quotas.values()), "selected_max_cells_per_donor": max(quotas.values()),
            "missing_cells_vs_plan": design["planned_total_cells"] - n,
            "cell_shortfall_donors": sum(c < selected["S_cells_per_donor"] for c in capacities.values()) if design["design_id"] == "Optimal_frozen" else 0,
            "donors_at_available_cell_capacity": sum(r["at_available_cell_capacity"] for r in records),
            "under_depth_donors": sum(r["under_depth"] for r in records),
            "expected_cell_weighted_achieved_UMI": sum(r["selected_cells"] * r["expected_achieved_mean_UMI"] for r in records) / n,
            "expected_UMI_deficit_fraction_at_selected_cells": sum(r["expected_missing_UMI"] for r in records) / (n * design["target_UMI_per_cell"]),
            "common_planned_budget_raw_read_pairs": budget, "nominal_design_raw_read_pairs": planned_cost,
            "unspent_planned_raw_read_pairs": max(0.0, budget - planned_cost),
            "capacity_only_planned_raw_read_pairs": capacity_cost,
            "capacity_only_budget_fraction": capacity_cost / budget,
            "actual_raw_read_cost_measured": False,
            "all_selected_donors_can_reach_target_mean_UMI": not any(r["under_depth"] for r in records),
        })
        rows.append(row)
    full_means = [r["mean_full_UMI"] for r in full]
    refs = []
    for name, label, value in [
        ("frozen_model_upper_bound", "冻结模型 U_MAX（候选端点）", umax),
        ("full_median_donor_mean", "Full：donor 均值的中位数", statistics.median(full_means)),
        ("full_cell_weighted_mean", "Full：所有细胞加权均值", sum(r["total_full_UMI"] for r in full) / sum(capacities.values())),
        ("full_min_donor_mean", "Full：donor 均值最小值", min(full_means)),
        ("full_max_donor_mean", "Full：donor 均值最大值", max(full_means)),
    ]:
        refs.append({"reference_id": name, "reference_zh": label, "UMI_per_cell": value,
                     "central_bridge_equivalent_reads_per_cell": reads_from_umi(value, uinf, k) if value < uinf else None,
                     "measured_raw_reads": False,
                     "full_donors_below_reference_UMI": sum(x < value - 1e-8 for x in full_means)})
    if hashes_before != {name: sha256(path) for name, path in paths.items()}:
        raise RuntimeError("An input changed during this audit")
    stat_after = args.h5ad.stat()
    if (stat_before.st_size, stat_before.st_mtime_ns) != (stat_after.st_size, stat_after.st_mtime_ns):
        raise RuntimeError("H5AD changed during resource scan")
    protocol = {
        "version": "SLE_ISOCOST_RESOURCE_AUDIT_V1", "status": "CANDIDATE_ONLY_NOT_EXECUTION_LOCKED",
        "scope": "resource-only audit; retrospective 256 donors including 78 pilot",
        "budget_definition": "total raw GEX read pairs planned, not monetary cost; pilot expenditure not added",
        "budget_source": str(paths["design"]), "budget": budget,
        "optimal_unchanged": True, "model_refit": False, "new_biological_evaluation": False,
        "new_count_thinning": False, "QC_or_feature_selection_changed": False,
        "depth_endpoint": "PROVISIONAL frozen model U_MAX, NOT measured maximum Full raw reads",
        "midpoints": "round-half-up arithmetic thirds of [floor(B/R_model_cap), total_available_cells]",
        "comparator_quota_rule": "integer capped-equal donor quotas; deterministic hash remainder; no outcome-based selection",
        "quota_seed": QUOTA_SEED, "cell_order_seed": lock["cell_order_seed"],
        "cell_order": "sort by (blake2b8_big_endian(f'{seed}|{donor}|{cell_id}'), cell_id); take nested prefix without replacement",
        "depth_rule": "R=B/N except fixed model cap (integer cell rounding leaves remainder); U=Uinf*R/(K+R)",
        "depth_preflight": "compare target U to full-all-gene mean UMI of exactly selected cells; no UMI upsampling",
        "actual_raw_read_cost_measured": False, "bridge_uncertainty_propagated": False,
        "h5ad_sha256_from_historical_lock_not_rehashed": lock["input_checksums"]["h5ad"],
        "input_paths": {name: str(path) for name, path in paths.items()}, "input_sha256": hashes_before,
        "h5ad_path": str(args.h5ad.resolve()), "h5ad_bytes": stat_after.st_size,
        "h5ad_mtime_ns": stat_after.st_mtime_ns,
        "data_access": ["obs donor_id, disease_state, cell index", "raw.X data and indptr only for all-gene UMI totals",
                        "frozen resource manifest, model constants and calibration", "historical realization resource columns"],
        "not_accessed_for_comparator_selection": ["gene effects", "cell type abundance", "IFN scores", "classifier AUC", "new biological recovery"],
    }
    summary = {
        "audit_status": "RESOURCE_AUDIT_COMPLETE", "execution_status": "HOLD_STRICT_REALIZED_ISOCOST",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "planned_budget_raw_GEX_read_pairs": budget, "donors": len(target), "pilot_donors": pilot_n,
        "full_total_cells": sum(capacities.values()), "full_mean_cells_per_donor": statistics.mean(capacities.values()),
        "full_median_cells_per_donor": statistics.median(capacities.values()),
        "optimal_reconstruction_max_full_UMI_mean_error": reconstruction_error,
        "all_full_donor_counts_and_UMI_means_match_manifest": True,
        "historical_inputs_unchanged": True, "new_biological_experiments_run": 0,
        "full_donors_outside_central_bridge_inverse_domain": sum(x >= uinf for x in full_means),
        "blockers_to_strict_comparison": ["Depth-max definition not established from actual Full raw reads",
            "Frozen Optimal has cell capacity and UMI depth shortfalls",
            "Provisional high-depth arm has UMI shortfalls in the retrospective counts",
            "Raw-read actual resource use cannot be measured from UMI counts alone"],
    }
    args.outdir.mkdir(parents=True, exist_ok=False)
    write_csv(args.outdir / "FIVE_DESIGN_CANDIDATES.csv", rows)
    write_csv(args.outdir / "DONOR_RESOURCE_PREFLIGHT.csv", [r for d in designs for r in preflight[d["design_id"]]])
    write_csv(args.outdir / "FULL_DONOR_RESOURCES.csv", full)
    write_csv(args.outdir / "DEPTH_REFERENCE_AUDIT.csv", refs)
    write_json(args.outdir / "AUDIT_PROTOCOL.json", protocol)
    write_json(args.outdir / "AUDIT_SUMMARY.json", summary)
    (args.outdir / "README_第一步结果.md").write_text(report_text(summary, rows, refs))
    snapshots = args.outdir / "source_snapshot"
    snapshots.mkdir()
    (snapshots / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    tests = ROOT / "scinfodesign/tests/test_sle_isocost_resource_audit.py"
    (snapshots / tests.name).write_bytes(tests.read_bytes())
    import shlex
    command = [str(ROOT / "Application/Layer 1A/.venv-layer1A/bin/python"),
               str(ROOT / "scinfodesign/scripts/run_sle_isocost_resource_audit.py"),
               "--h5ad", str(args.h5ad.resolve()), "--outdir", "NEW_NONEXISTENT_OUTPUT_DIRECTORY"]
    (args.outdir / "RUN_COMMAND.txt").write_text(shlex.join(command) + "\n")
    files = sorted(p for p in args.outdir.rglob("*") if p.is_file())
    (args.outdir / "CHECKSUMS.sha256").write_text("".join(f"{sha256(p)}  {p.relative_to(args.outdir)}\n" for p in files))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
