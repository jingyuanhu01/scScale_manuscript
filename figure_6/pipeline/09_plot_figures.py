"""Render Figure 6 A-H and calibration Figure S22 A-E from numerical results."""

from pathlib import Path
from importlib import import_module
import hashlib, json, shutil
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


def export_panels(out):
    """Collect publication artwork in one flat folder for manual assembly."""
    folder = out / "assembly"
    folder.mkdir(exist_ok=True)
    for directory in [folder, out / "panels"]:
        for name in ["Legend_D", "Legend_E"]:
            for ext in ["pdf", "svg", "png"]:
                (directory / f"{name}.{ext}").unlink(missing_ok=True)
    names = ([f"Figure6_{x}" for x in "BCDEFGH"]
             + [f"FigureS22_{x}" for x in "ABCDE"] + ["Legend_DE"])
    for name in names:
        for ext in ["pdf", "svg", "png"]:
            shutil.copy2(out / "panels" / f"{name}.{ext}", folder / f"{name}.{ext}")
    (folder / "README.md").write_text(
        "# Figure artwork\n\nFigure 6 B–H, Figure S22 A–E, and a shared D/E legend.\n"
        "PDF/SVG are vector artwork; PNG files are previews. Figure 6A is omitted.\n"
        "D/E use the shared palette. Existing/new refers to treated-pilot membership.\n"
    )
    return folder


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tables = import_module("08_generate_results").run(out / "tables")
    panels = out / "panels"
    panels.mkdir(exist_ok=True)
    for letter in "abcdefgh":
        getattr(figure6_plots, "panel_" + letter)(ROOT, tables, panels)
    for letter in "abcde":
        getattr(calibration_plots, "panel_" + letter)(ROOT, tables, panels)
    figure6_plots.acquisition(ROOT, tables, panels)
    assemble(
        out,
        "Figure6",
        [
            ("A", "panels/Figure6_A.pdf", (12, 15, 260, 245)),
            ("B", "panels/Figure6_B.pdf", (270, 15, 790, 285)),
            ("C", "panels/Figure6_C.pdf", (10, 270, 310, 940)),
            ("D", "panels/Figure6_D.pdf", (315, 300, 550, 465)),
            ("E", "panels/Figure6_E.pdf", (555, 300, 790, 465)),
            ("", "panels/Legend_DE.pdf", (315, 465, 790, 520)),
            ("F", "panels/Figure6_F.pdf", (315, 520, 545, 710)),
            ("G", "panels/Figure6_G.pdf", (550, 520, 790, 710)),
            ("H", "panels/Figure6_H.pdf", (310, 720, 790, 960)),
        ],
        800,
        970,
    )
    assemble(
        out,
        "FigureS22",
        [
            ("A", "panels/FigureS22_A.pdf", (10, 15, 455, 310)),
            ("B", "panels/FigureS22_B.pdf", (460, 15, 790, 330)),
            ("C", "panels/FigureS22_C.pdf", (10, 335, 390, 535)),
            ("D", "panels/FigureS22_D.pdf", (400, 335, 790, 535)),
            ("E", "panels/FigureS22_E.pdf", (120, 550, 680, 1260)),
        ],
        800,
        1270,
    )
    (panels / "preview.png").unlink(missing_ok=True)
    export_panels(out)
    files = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "FIGURE_RECEIPT.json"
    }
    (out / "FIGURE_RECEIPT.json").write_text(
        json.dumps(
            {
                "panels": {"Figure6": list("ABCDEFGH"), "FigureS22": list("ABCDE")},
                "files": files,
                "source": "preserved numerical results",
                "model_training": False,
                "model_inference": False,
                "panel_A": "New vector schematic of the same workflow; not a data plot.",
                "calibration": "Historical plotted diagnostics; see provenance/FIGURE_INPUTS.json.",
            },
            indent=2,
        )
        + "\n"
    )
    print("Generated Figure6.pdf and FigureS22.pdf in", out, flush=True)
