#!/usr/bin/env python3
"""05 — Generate the final Figure 2 and S4–S15 PNG/PDF files, then validate."""
from pathlib import Path
import subprocess
import sys
w=Path(__file__).resolve().parents[1]
for name in ['Figure2','Supplementary']:(w/'output'/name).mkdir(parents=True,exist_ok=True)
for command in [
 ['Rscript',w/'validation/verify_equations.R',w],
 ['Rscript',w/'05_generate_plots/prepare_panels.R',w],
 [sys.executable,w/'05_generate_plots/finalize_submission.py',w],
 ['Rscript',w/'05_generate_plots/supplementary.R',w],
 [sys.executable,w/'validation/validate.py'],
]:subprocess.run([str(x) for x in command],check=True)
print('Final plots:',w/'output')
