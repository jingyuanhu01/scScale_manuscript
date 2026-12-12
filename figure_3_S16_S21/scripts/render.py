#!/usr/bin/env python3
"""Render only Figure 3 and Figures S16-S21 from compact saved plotting data."""
import argparse,hashlib,json,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent.parent/'final')
 p.add_argument('--png',action='store_true',help='Also write optional PNG review copies')
 p.add_argument('--figure',choices=['all','3','S16','S16-S20','S21','scGPT','BBP'],default='all')
 a=p.parse_args()
 if a.figure=='S16-S20':a.figure='S16'
 root=Path(__file__).resolve().parent.parent
 manifest=json.loads((root/'PLOT_DATA.json').read_text())
 for name,record in manifest['exports'].items():
  if hashlib.sha256((root/name).read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Plot data changed: '+name)
 start=time.perf_counter();timings={}
 for key,module in [('3','plot_main'),('S16','plot_metrics'),('S21','plot_scvi'),('scGPT','plot_scgpt'),('BBP','plot_bbp')]:
  if a.figure not in ('all',key):continue
  t=time.perf_counter();__import__(module).main(a.output_dir,a.png);timings[key]=round(time.perf_counter()-t,3)
 print(json.dumps({'seconds':round(time.perf_counter()-start,3),'stages':timings,'output':str(a.output_dir),'mode':'saved final plot data; no training or refitting'},indent=2))
if __name__=='__main__':main()
