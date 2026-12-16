#!/usr/bin/env python3
"""Public inputs -> fixed preprocessing -> final fit -> pilot burn-in -> online training."""

from pathlib import Path
from importlib import import_module
import argparse, ast, hashlib, json, os, shutil, sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "third_party"))


def initialize(work):
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out = work / "config"
    out.mkdir(exist_ok=True)
    for source in (ROOT / "config").iterdir():
        if not source.is_file():
            continue
        target = out / source.name
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise RuntimeError(
                    "Configuration changed; use a new work directory: " + str(target)
                )
        else:
            shutil.copy2(source, target)
    os.environ["FIGURE6_WORK"] = str(work)
    return work


def verify():
    errors = []
    for path in (ROOT / "pipeline").glob("*.py"):
        try:
            ast.parse(path.read_text(), filename=str(path))
        except SyntaxError as exc:
            errors.append(str(exc))
    for manifest, base in [
        ("config/SHA256.json", ROOT / "config"),
        ("third_party/SOURCE_SHA256.json", ROOT / "third_party"),
    ]:
        for name, digest in json.loads((ROOT / manifest).read_text()).items():
            path = base / name
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                errors.append("Hash mismatch: " + str(path))
    cfg = json.loads((ROOT / "config/protocol.json").read_text())
    assert cfg["common_prefix_cells"] == 0 and cfg["policy_plan_cells"] == 500000
    assert cfg["common_prefix"] == []
    if errors:
        raise RuntimeError("\n".join(errors))
    print(
        "Static source/configuration checks passed. No scientific computation executed."
    )


def main():
    if sys.version_info < (3, 12):
        raise SystemExit(
            "This rebuild requires Python 3.12 or newer; see requirements.txt."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    d = sub.add_parser("download")
    d.add_argument("--cache", type=Path, default=ROOT / ".cache")
    d.add_argument("--source", choices=["all", "tahoe", "state"], default="all")
    d.add_argument("--dry-run", action="store_true")
    d.add_argument("--metadata-only", action="store_true")
    p = sub.add_parser("prepare")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument(
        "--phase",
        choices=["all", "metadata", "extract", "arrays", "encode"],
        default="all",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    f = sub.add_parser("fit")
    f.add_argument("--work", type=Path, required=True)
    b = sub.add_parser("burnin")
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--model", choices=["PRnet", "STATE"], required=True)
    t = sub.add_parser("online")
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--model", choices=["PRnet", "STATE"], required=True)
    t.add_argument(
        "--method",
        choices=["random", "iterative", "badge", "iterpert_fixed"],
        required=True,
    )
    t.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    t.add_argument("--save-cells", action="store_true")
    t.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for command in ["summarize", "figures"]:
        f = sub.add_parser(command)
        f.add_argument("--output", type=Path, default=ROOT / ("results" if command == "figures" else ".work/summaries"))
    sub.add_parser("verify")
    a = parser.parse_args()
    if a.stage == "verify":
        verify()
        return
    if a.stage == "download":
        run = import_module("01_download").run

        run(a.cache, a.source, a.dry_run, a.metadata_only)
        return
    if a.stage in ["summarize", "figures"]:
        module = "08_generate_results" if a.stage == "summarize" else "09_plot_figures"
        import_module(module).run(a.output)
        return
    work = initialize(a.work)
    if a.stage == "prepare":
        if a.phase != "encode":
            run = import_module("02_prepare").run

            run(a.cache / "public_tahoe", work, a.phase)
        if a.phase in ["all", "encode"]:
            run = import_module("03_encode").run

            run(work, a.cache / "se600m", a.device)
    elif a.stage == "fit":
        run = import_module("04_fit").run

        run(work)
    elif a.stage == "burnin":
        run = import_module("06_pilot_burnin").run

        run(work, a.model)
    elif a.stage == "online":
        os.environ["RESTART_SEED"] = str(a.seed)
        run = import_module("07_online_training").run

        run(work, a.model, a.method, a.seed, a.save_cells, a.device)


if __name__ == "__main__":
    main()
