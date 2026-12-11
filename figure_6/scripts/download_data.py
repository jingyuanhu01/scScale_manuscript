"""Download the pinned, public Tahoe-100M dataset anonymously; no SSH or login."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / '.cache')
    parser.add_argument('--source', choices=['public'], default='public',
                        help='Public Tahoe only (kept for command compatibility).')
    parser.add_argument('--metadata-only', action='store_true',
                        help='Download metadata and dataset documentation, not expression shards.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the pinned source and destination without downloading.')
    parser.add_argument('--max-workers', type=int, default=4)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error('--max-workers must be positive')
    config = json.loads((ROOT / 'manifests/tahoe_public.json').read_text())
    destination = args.cache.resolve() / 'public_tahoe'
    patterns = ['metadata/**', 'README.md', '*.json'] if args.metadata_only else None
    request = dict(repo_id=config['repo'], repo_type='dataset',
                   revision=config['revision'], local_dir=str(destination),
                   token=False, max_workers=args.max_workers)
    if patterns is not None:
        request['allow_patterns'] = patterns
    print(json.dumps(request, indent=2), flush=True)
    if args.dry_run:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(**request)
    # A receipt of a completed pinned download, not a new scientific validation.
    receipt = dict(repo=config['repo'], revision=config['revision'],
                   scope='metadata' if args.metadata_only else 'full_dataset',
                   anonymous=True, destination=str(destination))
    args.cache.mkdir(parents=True, exist_ok=True)
    name = 'TAHOE_METADATA_DOWNLOAD.json' if args.metadata_only else 'TAHOE_DOWNLOAD.json'
    (args.cache / name).write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
