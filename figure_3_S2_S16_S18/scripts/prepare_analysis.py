#!/usr/bin/env python3
"""Copy the grouped source bundle into a new original-layout workspace; never run it."""
import argparse, csv, hashlib, json
from pathlib import Path

LAB = '/n/holylabs/rongma_lab/Lab/scaling_law'
LOCAL = '/Users/jh/Projects/scaling_law'
TEXT = {'.py', '.R', '.ipynb', '.json', '.sbatch', '.md'}


def aliases(source):
    for marker in ('figure3_final_audit/01_information_scaling/code/upstream_global_rna/',
                   'figure3_final_audit/03_metric_relationship/code/upstream_preliminary_metrics/'):
        if marker in source:
            yield source.replace(marker, 'figure3_tcell_mi_validation/code/')
    marker = 'figure3_final_audit/03_metric_relationship/inputs/preliminary_metrics/'
    if marker in source:
        yield source.replace(marker, 'figure3_tcell_mi_validation/outputs/')
    marker = 'figure3_final_audit/01_information_scaling/inputs/global_rna/'
    if marker in source:
        yield source.replace(marker, 'figure3_tcell_mi_validation/outputs/07_umi_anchored_effective_fit/')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True, help='New directory; must not already exist')
    args = parser.parse_args()
    package = Path(__file__).resolve().parent.parent
    target = args.destination.expanduser().resolve()
    if target.exists() or target == package or package in target.parents:
        parser.error('Use a new directory outside this package; existing destinations are never overwritten')
    rows = list(csv.DictReader((package / 'ANALYSIS_SOURCES.tsv').open(), delimiter='\t'))
    planned = {}
    for row in rows:
        src = package / row['path']
        if package not in src.resolve().parents:
            raise ValueError('Unsafe package path')
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Hash mismatch: ' + row['path'])
        if src.suffix in TEXT:
            data = data.decode().replace(LAB, str(target)).replace(LOCAL, str(target)).encode()
        for relative in [row['source']] + list(aliases(row['source'])):
            dest = target / relative
            if target not in dest.resolve().parents:
                raise ValueError('Unsafe destination path')
            if relative in planned and planned[relative] != data:
                raise ValueError('Conflicting source aliases: ' + relative)
            planned[relative] = data
    target.mkdir(parents=True)
    for relative, data in planned.items():
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    receipt = dict(files=len(planned), analysis_executed=False,
                   source_package=str(package), historical_roots_replaced=[LAB,LOCAL],
                   omitted_inputs='See the source package DATA.md; raw/prepared matrices and model outputs are not included.')
    (target / 'PACKAGE_RESTORATION.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))

if __name__ == '__main__':
    main()
