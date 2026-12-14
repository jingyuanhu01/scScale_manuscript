# Figure 5 archive verification · 2026-12-13

[SOURCE_MANIFEST.tsv](SOURCE_MANIFEST.tsv) records original absolute paths, original SHA256 values and package SHA256 values. The [README](README.md) maps panels A–G to the corresponding scripts and frozen inputs and records the comparison with manuscript (34), page 17. The archived reference PDF has SHA256 `c87b4cee374ec88defd746da5320b5f9849720a10ec683a2c2f340cbb40b9d8f`. Its decoded page stream and all seven decoded panel streams match the embedded manuscript figure.

The following commands were run against a fresh extraction, from the directory containing the archive. The existing Python environment supplied the dependencies in `requirements.txt`. pdfLaTeX and Poppler came from the server. Neither command uses raw counts or fits the models.

```sh
archive="$PWD/figure_5_latest.tar.gz"
runtime="$PWD/Application/Layer 1A/.venv-layer1A/bin/python"
check=$(mktemp -d /tmp/figure5-archive.XXXXXX)
gzip -t "$archive"
tar -xzf "$archive" -C "$check"
cd "$check"
python3 figure_5/verify.py
"$runtime" -m pip check
PYTHONDONTWRITEBYTECODE=1 "$runtime" figure_5/render.py compose --out "$check/composed"
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$check/mpl" "$runtime" figure_5/render.py redraw --out "$check/redrawn"
ref="$check/figure_5/scinfodesign/outputs/328_sle_single_page_layout/figures"
pdftoppm -r 144 -png -singlefile "$ref/F5_SLE_updated.pdf" "$check/reference"
pdftoppm -r 144 -png -singlefile "$check/composed/F5_SLE_updated.pdf" "$check/composed"
pdftoppm -r 144 -png -singlefile "$check/redrawn/F5_SLE_updated.pdf" "$check/redrawn"
cmp "$check/reference.png" "$check/composed.png"
cmp "$check/reference.png" "$check/redrawn.png"
for panel in "$ref"/Panel_*.pdf; do
    pdftoppm -r 144 -png -singlefile "$panel" "$check/reference_panel"
    pdftoppm -r 144 -png -singlefile "$check/redrawn/panels/${panel##*/}" "$check/redrawn_panel"
    cmp "$check/reference_panel.png" "$check/redrawn_panel.png"
done
```

`verify.py` checked 170 source-derived files, the reference PDF hash, the frozen cost optimum, all five Panel D metric summaries, and 240 Panel G recovery states. The DE recoveries from the frozen 20-repeat tables were 75.9562 ± 1.2911% (RMT), 71.7131 ± 1.1398% (Deeper), and 50.7869 ± 1.6086% (More cells). The recomposed PDF, the redrawn PDF and each of its seven panels matched their archived references pixel for pixel at 144 dpi. Archive inspection found only regular files and directories, with no symbolic or hard links. External inputs for running the upstream experiments are documented in the README and were outside the plotting verification.
