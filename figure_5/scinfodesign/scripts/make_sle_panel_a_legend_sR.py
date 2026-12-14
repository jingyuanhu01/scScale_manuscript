#!/usr/bin/env python3
"""
Schematic 3-D panel in one ordinary coordinate system:
    x = cells per donor n,  y = GEX read pairs per cell r,  z = MI retention (0-1).

Illustrative surfaces only (NOT the fitted RMT model):
    R(n, r) = n/(n+a) * r/(r+b)   on normalised axes,  with a_L > a_G and b_L > b_G,
so the Global surface (purple) lies above the Local surface (amber) everywhere.
Horizontal planes z = tau_G and z = tau_L cut each surface along its requirement
curve; the star is argmin n*r subject to R_G >= tau_G and R_L >= tau_L.

Usage:  python make_design_schematic.py [--out STEM] [--no-letter]
        -> STEM.png (600 dpi), STEM.pdf, STEM.svg
"""
import argparse
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.path import Path
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

# =============================================================================
# CONFIG
# =============================================================================
N_MIN = 0.12                      # lower end of the normalised n and r axes
PARAMS = {                        # (a, b, tau)
    "G": (0.06, 0.06, 0.75),
    "L": (0.90, 0.50, 0.21),
}
PILOT = 0.19                      # pilot covers u, v in [0, PILOT]   (u -> n, v -> r)
PILOT_DOTS = 5                    # dots per side (those under the label are skipped)
H = 0.82                          # drawn height of MI retention 0 -> 1
SX = 1.30                         # drawn length of the n axis (box is SX x 1 x H)
AZIM, ELEV = 262.0, 20.0          # camera; the low (pilot) corner of the box faces the viewer

COLORS = {
    "G": dict(surf="#CFC5EA", deep="#5B3F9E", pilot="#6950AD", line="#4A2C88",
              plane="#9483CF", edge="#5B3F9E"),
    "L": dict(surf="#F9E1B3", deep="#C98112", pilot="#E3992C", line="#AD6500",
              plane="#F2B655", edge="#C47F12"),
}
PANE, PANE_EDGE, GRID = "#F4F3F1", "#AFACA6", "#E0DED9"
STAR_FACE, STAR_EDGE, PIN = "#E3382B", "#FFFFFF", "#C42B21"
INK, INK2 = "#1E1E1E", "#57534E"
PLANE_ALPHA = 0.30
FONT, FS = "DejaVu Sans", 8.5             # match the other panels when placed at 100 %
LETTER_FS = 12.0
PILOT_FS = 7.0                      # size of the 'Pilot' labels
TARGET_WIDTH = 370.0 / 72                  # inches of the exported panel

# =============================================================================
# model
# =============================================================================
def to_nr(u):
    return N_MIN + (1.0 - N_MIN) * np.asarray(u, float)

def retention(key, u, v):
    a, b, _ = PARAMS[key]
    n, r = to_nr(u), to_nr(v)
    return n / (n + a) * r / (r + b)

def requirement_curve(key, m=600):
    """R = tau inside the unit square, ordered from the u = 1 edge to the v = 1 edge."""
    tau = PARAMS[key][2]
    th = np.linspace(1e-4, np.pi / 2 - 1e-4, 4000)
    c, s = np.cos(th), np.sin(th)
    hi = 1.0 / np.maximum(c, s)
    ok = retention(key, hi * c, hi * s) > tau
    lo = np.zeros_like(th)
    for _ in range(60):                       # bisection along rays from the low corner
        mid = 0.5 * (lo + hi)
        above = retention(key, mid * c, mid * s) > tau
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    t = 0.5 * (lo + hi)
    u, v = (t * c)[ok], (t * s)[ok]
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(u), np.diff(v)))]
    q = np.linspace(0, arc[-1], m)
    return np.interp(q, arc, u), np.interp(q, arc, v)

def selected_design():
    """argmin n*r  s.t.  R_G >= tau_G  and  R_L >= tau_L."""
    g = np.linspace(0, 1, 1601)
    U, V = np.meshgrid(g, g, indexing="ij")
    ok = (retention("G", U, V) >= PARAMS["G"][2]) & (retention("L", U, V) >= PARAMS["L"][2])
    cost = to_nr(U) * to_nr(V)
    cost[~ok] = np.inf
    i = np.unravel_index(np.argmin(cost), cost.shape)
    return U[i], V[i]

# =============================================================================
# camera (orthographic)
# =============================================================================
_az, _el = np.deg2rad(AZIM), np.deg2rad(ELEV)
CAM = np.array([np.cos(_az) * np.cos(_el), np.sin(_az) * np.cos(_el), np.sin(_el)])  # towards viewer
RIGHT = np.array([-np.sin(_az), np.cos(_az), 0.0])
UP = np.cross(CAM, RIGHT)

def proj(x, y, z):
    x, y, z = np.broadcast_arrays(*(np.asarray(t, float) for t in (x, y, z)))
    x = SX * x
    return (x * RIGHT[0] + y * RIGHT[1] + z * RIGHT[2],
            x * UP[0] + y * UP[1] + z * UP[2])

def height(key, u, v):
    return H * retention(key, u, v)

def hidden_by(key, x, y, z):
    """True if the segment from (x, y, z) towards the viewer crosses surface `key`."""
    t = np.linspace(1e-3, 4.0, 3000)
    px, py, pz = x + t * CAM[0] / SX, y + t * CAM[1], z + t * CAM[2]
    inside = (px >= 0) & (px <= 1) & (py >= 0) & (py <= 1)
    if not inside.any():
        return False
    d = pz[inside] - height(key, px[inside], py[inside])
    return (d.min() < 0) and (d.max() > 0)

# =============================================================================
# drawing helpers
# =============================================================================
LIGHT = np.array([-0.30, -0.85, 0.75]); LIGHT /= np.linalg.norm(LIGHT)

def mix(c1, c2, w):
    return (1 - w) * np.array(to_rgb(c1)) + w * np.array(to_rgb(c2))

def shaded_rgba(key, hexcol, deep, u, v, strength):
    z = height(key, u, v)
    du = np.gradient(z, u[:, 0], axis=0); dv = np.gradient(z, v[0, :], axis=1)
    nrm = np.stack([-du, -dv, np.ones_like(z)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    k = np.clip(((nrm @ LIGHT) - 0.84) * 3.2, -1, 1)[..., None]
    base = np.array(to_rgb(hexcol))
    lit = base + (1 - base) * k * strength                            # towards white
    shade = base + (np.array(to_rgb(deep)) - base) * (-k) * strength   # towards a deeper same hue
    col = np.where(k > 0, lit, shade)
    return np.concatenate([np.clip(col, 0, 1), np.ones(z.shape + (1,))], -1)

def draw_mesh(ax, key, hexcol, deep, u1, v1, zo, n=150, strength=0.20, clip=None):
    u, v = np.meshgrid(np.linspace(0, u1, n), np.linspace(0, v1, n), indexing="ij")
    X, Y = proj(u, v, height(key, u, v))
    qm = ax.pcolormesh(X, Y, shaded_rgba(key, hexcol, deep, u, v, strength),
                       shading="gouraud", zorder=zo, rasterized=True)
    if clip is not None:
        qm.set_clip_path(clip, ax.transData)

def draw_on_surface(ax, key, u, v, clip=None, **kw):
    X, Y = proj(u, v, height(key, u, v))
    ln, = ax.plot(X, Y, **kw)
    if clip is not None:
        ln.set_clip_path(clip, ax.transData)

def surface_grid(ax, key, zo, clip=None, step=0.2):
    t = np.linspace(0, 1, 200)
    for val in np.arange(step, 1 - 1e-9, step):
        for u, v in ((np.full_like(t, val), t), (t, np.full_like(t, val))):
            draw_on_surface(ax, key, u, v, clip=clip, color="white", lw=0.4, alpha=0.6,
                            zorder=zo, solid_capstyle="butt")

def seg(ax, p0, p1, **kw):
    X, Y = proj(*np.array([p0, p1], float).T)
    return ax.plot(X, Y, **kw)

# =============================================================================
# box: floor + two back walls with light grid, MI-retention axis
# =============================================================================
def draw_box(ax, zo=1):
    for u, v, z in (([0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]),      # floor
                    ([1, 1, 1, 1], [0, 1, 1, 0], [0, 0, H, H]),      # wall u = 1
                    ([0, 1, 1, 0], [1, 1, 1, 1], [0, 0, H, H])):     # wall v = 1
        X, Y = proj(np.array(u), np.array(v), np.array(z))
        ax.fill(X, Y, color=PANE, lw=0, zorder=zo)
    kw = dict(color=GRID, lw=0.5, zorder=zo + 0.01)
    for f in (0.25, 0.5, 0.75):
        seg(ax, (1, 0, H * f), (1, 1, H * f), **kw); seg(ax, (0, 1, H * f), (1, 1, H * f), **kw)
        seg(ax, (1, f, 0), (1, f, H), **kw); seg(ax, (f, 1, 0), (f, 1, H), **kw)
        seg(ax, (f, 0, 0), (f, 1, 0), **kw); seg(ax, (0, f, 0), (1, f, 0), **kw)
    kw = dict(color=PANE_EDGE, lw=0.6, zorder=zo + 0.02)
    for p0, p1 in (((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)),
                   ((0, 1, 0), (1, 1, 0)), ((1, 1, 0), (1, 1, H)), ((1, 0, 0), (1, 0, H)),
                   ((0, 1, 0), (0, 1, H)), ((1, 0, H), (1, 1, H)), ((0, 1, H), (1, 1, H))):
        seg(ax, p0, p1, **kw)

# =============================================================================
# one surface + its requirement plane
# =============================================================================
def draw_layer(ax, key, zo):
    col = COLORS[key]
    tau = PARAMS[key][2]
    z_req = H * tau
    edge_col = mix(col["surf"], col["line"], 0.45)
    t = np.linspace(0, 1, 300)
    edges = [(t, 0 * t), (0 * t, t), (0 * t + 1, t), (t, 0 * t + 1)]

    # (1) whole surface; what is drawn here ends up *under* the plane where R < tau
    draw_mesh(ax, key, col["surf"], col["deep"], 1, 1, zo)
    draw_mesh(ax, key, col["pilot"], col["line"], PILOT, PILOT, zo + 0.02, n=80, strength=0.25)
    surface_grid(ax, key, zo + 0.04)
    for u, v in edges:
        draw_on_surface(ax, key, u, v, color=edge_col, lw=0.6, zorder=zo + 0.05)
    for u, v in ((0 * t + PILOT, t * PILOT), (t * PILOT, 0 * t + PILOT)):
        draw_on_surface(ax, key, u, v, color=col["line"], lw=0.7, zorder=zo + 0.06)

    # (2) requirement plane z = tau over the whole box footprint
    pu = np.array([0, 1, 1, 0, 0]); pv = np.array([0, 0, 1, 1, 0])
    X, Y = proj(pu, pv, z_req)
    ax.fill(X, Y, color=col["plane"], alpha=PLANE_ALPHA, lw=0, zorder=zo + 0.10)
    ax.plot(X, Y, color=col["edge"], lw=0.6, ls=(0, (3.5, 2.2)), zorder=zo + 0.11)

    # (3) the part of the surface above the plane, redrawn on top of it
    cu, cv = requirement_curve(key)
    bu = np.r_[cu, cu[-1] + (1 - cu[-1]) * t, 0 * t + 1]
    bv = np.r_[cv, 0 * t + 1, 1 - (1 - cv[0]) * t]
    X, Y = proj(bu, bv, height(key, bu, bv))
    clip = Path(np.c_[X, Y])
    draw_mesh(ax, key, col["surf"], col["deep"], 1, 1, zo + 0.20, clip=clip)
    surface_grid(ax, key, zo + 0.21, clip=clip)
    for u, v in edges[2:]:
        draw_on_surface(ax, key, u, v, clip=clip, color=edge_col, lw=0.6, zorder=zo + 0.22)

    # (4) requirement curve = plane  intersect  surface
    X, Y = proj(cu, cv, z_req)
    ax.plot(X, Y, color="white", lw=2.6, solid_capstyle="round", zorder=zo + 0.30)
    ax.plot(X, Y, color=col["line"], lw=1.8, solid_capstyle="round", zorder=zo + 0.31)

# =============================================================================
# figure
# =============================================================================
def label(ax, xy, text, ha="center", va="center", color=INK, size=None, weight="normal",
          style="normal", halo=None, zorder=45):
    t = ax.text(xy[0], xy[1], text, ha=ha, va=va, color=color, fontsize=size or FS,
                fontweight=weight, fontstyle=style, zorder=zorder)
    if halo:                                                  # keeps text legible over the dots
        t.set_path_effects([pe.withStroke(linewidth=2.6, foreground=halo)])
    return t

def draw_figure(figsize, show_letter):
    plt.rcParams.update({
        "font.family": FONT, "font.size": FS,
        "mathtext.fontset": "custom", "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
        "mathtext.cal": FONT,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect("equal"); ax.axis("off")

    draw_box(ax, 1)
    draw_layer(ax, "L", 10)

    # selected design and the vertical line to the Global surface
    us, vs = selected_design()
    zs, zh = H * PARAMS["L"][2], height("G", us, vs)
    zz = np.linspace(zs + 1e-3, zh - 1e-3, 300)
    vis = np.array([not hidden_by("G", us, vs, z) for z in zz])
    X, Y = proj(us, vs, zz)
    ax.plot(np.where(vis, X, np.nan), np.where(vis, Y, np.nan), color=PIN, lw=1.0,
            ls=(0, (3, 2)), zorder=15)
    ax.plot(np.where(~vis, X, np.nan), np.where(~vis, Y, np.nan), color=PIN, lw=0.8,
            ls=(0, (1, 1.8)), alpha=0.8, zorder=29)

    draw_layer(ax, "G", 20)

    Xh, Yh = proj(us, vs, zh)
    ax.scatter([Xh], [Yh], s=16, facecolor="white", edgecolor=PIN, linewidth=1.0, zorder=29.5)
    Xs, Ys = proj(us, vs, zs)
    ax.scatter([Xs], [Ys], s=90, marker="*", facecolor=STAR_FACE, edgecolor=STAR_EDGE,
               linewidth=0.8, zorder=30)
    print(f"design u*={us:.3f} v*={vs:.3f}  R_L={retention('L', us, vs):.3f}  "
          f"R_G={retention('G', us, vs):.3f}  (tau_G={PARAMS['G'][2]}, tau_L={PARAMS['L'][2]})")

    # ---------------- axes on the box edges (connected: r -- origin -- n -- corner -- z) ----------------
    Xc, Yc = proj(0.5, 0.5, 0)                               # floor centre, to orient ticks outward
    def edge_axis(p0, p1, ticks, title, tick_len=0.025):
        P0, P1 = np.array(proj(*p0)), np.array(proj(*p1))
        d = (P1 - P0) / np.hypot(*(P1 - P0))
        nrm = np.array([d[1], -d[0]])
        if np.dot(nrm, 0.5 * (P0 + P1) - np.array([Xc, Yc])) < 0:
            nrm = -nrm                                       # point away from the box
        ax.plot(*zip(P0, P1), color=INK2, lw=0.8, zorder=40, solid_capstyle="butt")
        for f, txt in ticks:
            T = P0 + f * (P1 - P0)
            ax.plot(*zip(T, T + tick_len * nrm), color=INK2, lw=0.7, zorder=40)
        ang = np.degrees(np.arctan2(d[1], d[0]))
        ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
        L = 0.5 * (P0 + P1) + 0.08 * nrm
        label(ax, L, title).set(rotation=ang, rotation_mode="anchor")
    cells = lambda c: (c - 500) / 4500                       # illustrative tick labels
    reads = lambda k: (k - 1) / 14
    edge_axis((0, 0, 0), (1, 0, 0), [(cells(c), f"{c}") for c in (500, 2500, 5000)],
              "Cells per donor")
    edge_axis((0, 0, 0), (0, 1, 0), [(reads(k), f"{k}") for k in (1, 7, 15)],
              "GEX read pairs per cell")
    tick = 0.025
    seg(ax, (1, 0, 0), (1, 0, H), color=INK2, lw=0.8, zorder=40)
    for f in (0, 0.5, 1):
        X0, Y0 = proj(1, 0, H * f)
        ax.plot([X0, X0 + tick], [Y0, Y0], color=INK2, lw=0.7, zorder=40)
        label(ax, (X0 + tick + 0.012, Y0), f"{f:.1f}", ha="left", color=INK2, size=FS - 1)
    Xa, Ya = proj(1, 0, H * 0.5)
    label(ax, (Xa + 0.22, Ya), "MI retention", ha="center").set_rotation(90)

    # ---------------- legend & letter ----------------
    ax.autoscale_view()
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 - 0.58, x1 + 0.18); ax.set_ylim(y0 - 0.13, y1 + 0.055)
    # ---------------- direct labels ----------------
    c = PILOT * 0.5                                           # written on each pilot patch
    for key, fg, zo in (("G", "white", 20), ("L", INK, 10)):
        txt = label(ax, proj(c, c, height(key, c, c)), "Pilot", weight="bold", size=PILOT_FS,
                    color=fg, zorder=46)                     # no halo: transparent background
        bb = txt.get_window_extent(fig.canvas.get_renderer()).expanded(1.12, 1.15)
        d = (np.arange(PILOT_DOTS) + 0.5) / PILOT_DOTS * PILOT
        du, dv = np.meshgrid(d, d, indexing="ij")
        X, Y = proj(du, dv, height(key, du, dv))
        pix = ax.transData.transform(np.c_[X.ravel(), Y.ravel()])
        keep = ~((pix[:, 0] > bb.x0) & (pix[:, 0] < bb.x1) & (pix[:, 1] > bb.y0) & (pix[:, 1] < bb.y1))
        ax.scatter(X.ravel()[keep], Y.ravel()[keep], s=5, facecolor="white",
                   edgecolor=COLORS[key]["line"], linewidth=0.45, zorder=zo + 0.07)
    for key, (u, v) in (("G", (0.80, 0.80)), ("L", (0.80, 0.08))):
        label(ax, proj(u, v, height(key, u, v)), "Extrapolation", style="italic",
              color=INK, size=FS)

    handles = [
        Line2D([], [], color=COLORS["G"]["line"], lw=1.8, label="Global requirement"),
        Line2D([], [], color=COLORS["L"]["line"], lw=1.8, label="Local requirement"),
        Line2D([], [], color="none", marker="*", markersize=7.5, markerfacecolor=STAR_FACE,
               markeredgecolor="white", markeredgewidth=0.5, label="Selected design\n$(s^*, R^*)$"),
    ]
    Xr, _ = proj(1, 0, 0)                                    # right of the MI-retention label
    _, Ym = proj(1, 0, 0.5 * H)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, 0.88),
              bbox_transform=fig.transFigure, frameon=False, fontsize=8, handlelength=1.3,
              borderaxespad=0.0, labelspacing=0.45, handletextpad=0.4)
    if show_letter:
        ax.text(0.0, 1.0, "A", transform=ax.transAxes, ha="left", va="top",
                fontsize=LETTER_FS, fontweight="bold", color=INK)
    return fig

def build(out_stem, show_letter=True):
    # Fixed page dimensions match the existing top-left slot in the main figure.
    fig = draw_figure((370 / 72, 212 / 72), show_letter)
    fig.canvas.draw()
    for ext in (".png", ".pdf", ".svg"):
        fig.savefig(out_stem + ext, dpi=600, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="design_schematic")
    ap.add_argument("--no-letter", action="store_true")
    a = ap.parse_args()
    build(a.out, show_letter=not a.no_letter)



