"""Compose Figure 5 from archived panels or redraw A–G from frozen inputs."""
import argparse
from pathlib import Path
import re
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parent
ARCHIVE = PACKAGE / "scinfodesign/outputs/328_sle_single_page_layout/figures"


def redraw(destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(PACKAGE / "scinfodesign/scripts"))
    import reflow_sle_for_single_page as final
    import update_sle_information_retention_label as surfaces

    panels = destination / "panels"
    panels.mkdir()
    (destination / "source_snapshot").mkdir()
    final.FIG = final.previous.FIG = panels
    final.OUT = final.previous.OUT = destination
    # plot is the shared 311 module, and plot.plot is the shared 308 module.
    final.plot.OUT = destination
    final.plot.FIG = final.plot.plot.FIG = panels
    final.plot.plot.OUT = ARCHIVE.parent
    final.plot.plot.style()
    final.workflow()
    final.minimum_cost()
    final.previous.panel_d()
    final.clinical()
    final.recovery()

    # Panel B's 301 script also composes an obsolete layout. Use its drawing
    # and label treatment only, with the same schematic and style.
    original = surfaces.original
    original.style.teacher.base.old.design.original.set_style()
    fig = original.schematic.draw_figure((370 / 72, 180 / 72), show_letter=False)
    fig.canvas.draw()
    ax = fig.axes[0]
    label = next(t for t in ax.texts if t.get_text() == "GEX read pairs per cell")
    lower = label.get_window_extent(fig.canvas.get_renderer()).y0
    clearance = 5 * fig.dpi / 72
    if lower < clearance:
        dy = clearance - lower
        dx = dy / np.tan(np.radians(label.get_rotation()))
        transform = label.get_transform()
        label.set_position(transform.inverted().transform(
            transform.transform(label.get_position()) + [dx, dy]))
    next(t for t in ax.texts if t.get_text() == "MI retention").set_text("Information retention")
    fig.savefig(panels / "Panel_B_retention_surfaces.pdf", dpi=400, facecolor="white")
    plt.close(fig)
    return panels


def compose(panels, destination):
    source = ARCHIVE / "Figure_5_SLE_USD_20repeats.tex"
    # Preserve the seven approved placements and replace their host-specific paths.
    def replace(match):
        panel = panels / match[1]
        if not panel.is_file():
            raise FileNotFoundError(panel)
        return r"\detokenize{" + str(panel) + "}"

    tex, count = re.subn(r"\\detokenize\{[^}]+/(Panel_[^/}]+\.pdf)\}", replace, source.read_text())
    if count != 7:
        raise ValueError(f"Expected seven placements, found {count}")
    (destination / "F5_SLE_updated.tex").write_text(tex)
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "F5_SLE_updated.tex"],
        cwd=destination, check=True, stdout=subprocess.DEVNULL,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["compose", "redraw"])
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    destination = args.out.resolve()
    if (PACKAGE / "scinfodesign") in destination.parents:
        parser.error("Write outside the archived scinfodesign tree")
    destination.mkdir(parents=True, exist_ok=False)
    panels = redraw(destination) if args.mode == "redraw" else ARCHIVE
    compose(panels, destination)
    print(destination / "F5_SLE_updated.pdf")


if __name__ == "__main__":
    main()
