"""Anonymous public downloads at recorded revisions. No SSH or private archives."""

from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]


def run(cache, source="all", dry_run=False, metadata_only=False):
    cfg = json.loads((ROOT / "config/protocol.json").read_text())
    cache = Path(cache)
    jobs = []
    if source in ["all", "tahoe"]:
        options = dict(
            repo_id=cfg["tahoe"]["repo"],
            repo_type="dataset",
            revision=cfg["tahoe"]["revision"],
            local_dir=str(cache / "public_tahoe"),
            token=False,
            max_workers=4,
        )
        if metadata_only:
            options["allow_patterns"] = ["metadata/**", "README.md"]
        jobs.append(options)
    if source in ["all", "state"]:
        jobs.append(
            dict(
                repo_id=cfg["se"]["repo"],
                repo_type="model",
                revision=cfg["se"]["revision"],
                local_dir=str(cache / "se600m"),
                allow_patterns=[
                    "model.safetensors",
                    "config.yaml",
                    "protein_embeddings.pt",
                ],
                token=False,
                max_workers=4,
            )
        )
    for options in jobs:
        print(json.dumps(options, indent=2), flush=True)
        if dry_run:
            continue
        from huggingface_hub import snapshot_download

        snapshot_download(**options)
        if options["repo_type"] == "model":
            for name in options["allow_patterns"]:
                path = cache / "se600m" / name
                h = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024**2), b""):
                        h.update(block)
                assert h.hexdigest() == cfg["se"]["files"][name]["sha256"], name
