"""Export Figure 6 panels and Figure S22 into two publication folders."""
from pathlib import Path
from importlib import import_module
from tempfile import TemporaryDirectory
import shutil
import pymupdf
import figure6_plots, calibration_plots

ROOT = Path(__file__).resolve().parents[1]


def assemble(out, name, placements, width, height):
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    for label, filename, rect in placements:
        with pymupdf.open(out / filename) as panel:
            page.show_pdf_page(pymupdf.Rect(rect), panel, 0)
        page.insert_text((rect[0], rect[1] + 19), label, fontsize=19.6, fontname="hebo")
    doc.set_metadata(
        {"title": name, "subject": "Regenerated from preserved numerical results"}
    )
    doc.save(out / (name + ".pdf"), garbage=4, deflate=True)
    page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7)).save(out / (name + ".png"))
    doc.close()


def run(out):
    out = Path(out).resolve()
    main = out / "figures"
    supplement = out / "supplementary_figures"
    main.mkdir(parents=True, exist_ok=True)
    supplement.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="figure6-render-") as temporary:
        work = Path(temporary)
        tables = import_module("08_generate_results").run(work / "tables")
        panels = work / "panels"
        panels.mkdir()
        for letter in "bcdefgh":
            getattr(figure6_plots, "panel_" + letter)(ROOT, tables, panels)
        for letter in "abcde":
            getattr(calibration_plots, "panel_" + letter)(ROOT, tables, panels)
        assemble(work, "FigureS22", [
            ("A", "panels/FigureS22_A.pdf", (10, 15, 455, 310)),
            ("B", "panels/FigureS22_B.pdf", (460, 15, 790, 330)),
            ("C", "panels/FigureS22_C.pdf", (10, 335, 390, 535)),
            ("D", "panels/FigureS22_D.pdf", (400, 335, 790, 535)),
            ("E", "panels/FigureS22_E.pdf", (120, 550, 680, 1260)),
        ], 800, 1270)
        for name in [f"Figure6_{x}" for x in "BCDEFGH"] + ["Legend_DE"]:
            for ext in ["pdf", "png", "svg"]:
                shutil.copy2(panels / f"{name}.{ext}", main / f"{name}.{ext}")
        for name in [f"FigureS22_{x}" for x in "ABCDE"]:
            for ext in ["pdf", "png", "svg"]:
                shutil.copy2(panels / f"{name}.{ext}", supplement / f"{name}.{ext}")
        for ext in ["pdf", "png"]:
            shutil.copy2(work / f"FigureS22.{ext}", supplement / f"FigureS22.{ext}")
    # Preserve the user's final PowerPoint assembly, including its custom panel A.
    for ext in ["pdf", "png"]:
        source = ROOT / "results/figures" / f"Figure6.{ext}"
        target = main / source.name
        if source.exists() and source.resolve() != target.resolve():
            shutil.copy2(source, target)
    print("Figures written to", main, "and", supplement, flush=True)
