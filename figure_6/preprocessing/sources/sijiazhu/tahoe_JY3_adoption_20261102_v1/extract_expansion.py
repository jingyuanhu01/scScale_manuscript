"""Run the teammate's unchanged extraction function with our own output root."""
from pathlib import Path
import sys
import pyarrow as pa

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

ROOT = (Path(__file__).resolve().parent / 'runtime').resolve() / 'expansion20x20'
ns = {}
exec((ROOT / 'source_pipeline.py').read_text().split('p=argparse.ArgumentParser')[0], ns)
ns['W'] = ROOT
ns['extract'](int(sys.argv[1]))
