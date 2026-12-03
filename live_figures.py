"""
live_figures.py
Live pictures for the Newmark app. They are redrawn from the current inputs:

  slope_sketch(...)      the slope, slip plane, water table and block, with
                         the inputs and results written on the picture
  sliding_animation(...) GIF: the block slides down the slope while
                         a(t), v_rel(t) and D(t) are drawn

The sketch is schematic: the slope angle is true, the depths of the slip
plane and the water table are drawn in proportion to each other but not to
the slope length, and the block movement is exaggerated so it can be seen.
"""

import io
import math
import os
import tempfile

import numpy as np

import newmark_tool as nt

SOIL = "#e8dcc4"
SOIL_EDGE = "#b8a27a"
BLOCK_DRY = "#155e6b"
BLOCK_WET = "#d2702c"
WATER = "#2f7fc1"
SLIP = "#222222"
TEXT = "#333333"


def block_colour(fs):
    """Colour of the block from the factor of safety."""
    if fs is None:
        return BLOCK_DRY
    if fs <= 1.0:
        return "#c0392b"      # red: fails without earthquake
    if fs < 1.3:
        return "#e08a1e"      # orange: marginal
    return "#2e8b57"          # green: stable

L_SLOPE = 10.0      # drawn slope length
D_SLIP = 1.3        # drawn (perpendicular) depth of the slip plane
BLOCK_W = 1.8       # drawn block length along the slope
BLOCK_T0 = 5.6      # start position of the block (distance up the slope)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _geometry(beta):
    b = math.radians(beta)
    e = np.array([math.cos(b), math.sin(b)])       # up the slope
    n = np.array([math.sin(b), -math.cos(b)])      # into the soil
    return e, n


def _pt(e, n, t, off):
    return e * t + n * off


def _block_xy(e, n, t0):
    return np.array([_pt(e, n, t0, D_SLIP), _pt(e, n, t0 + BLOCK_W, D_SLIP),
                     _pt(e, n, t0 + BLOCK_W, 0.0), _pt(e, n, t0, 0.0)])


def _draw_slope(ax, beta, z=None, dw=None, colour=BLOCK_DRY):
    """Draw ground, slip plane, water table and the block. Returns the block patch."""
    from matplotlib.patches import Polygon
    e, n = _geometry(beta)
    crest = e * L_SLOPE
    left, right = -4.0, crest[0] + 4.0
    bottom = -D_SLIP / math.cos(math.radians(beta)) - 1.5

    ground = [(left, bottom), (left, 0), (0, 0), tuple(crest),
              (right, crest[1]), (right, bottom)]
    ax.add_patch(Polygon(ground, closed=True, fc=SOIL, ec="none", zorder=1))
    ax.plot([left, 0, crest[0], right], [0, 0, crest[1], crest[1]],
            color=SOIL_EDGE, lw=2, zorder=2)

    # slip plane, parallel to the slope at depth z
    s0, s1 = _pt(e, n, 0.6, D_SLIP), _pt(e, n, L_SLOPE - 0.3, D_SLIP)
    ax.plot([s0[0], s1[0]], [s0[1], s1[1]], ls="--", color=SLIP, lw=1.4, zorder=4,
            label="slip plane")

    # water table, drawn in proportion to dw / z
    if dw is not None and z:
        off = D_SLIP * min(dw / z, 1.6)
        w0, w1 = _pt(e, n, 0.9, off), _pt(e, n, L_SLOPE - 0.1, off)
        ax.plot([w0[0], w1[0]], [w0[1], w1[1]], color=WATER, lw=1.6, zorder=3,
                label="water table")

    block = Polygon(_block_xy(e, n, BLOCK_T0), closed=True,
                    fc=colour, ec="black", lw=1.2, zorder=5)
    ax.add_patch(block)

    # arrow showing the sliding direction
    mid = _pt(e, n, BLOCK_T0 + BLOCK_W + 0.9, -0.55)
    tip = mid - e * 0.9
    ax.annotate("", xy=tip, xytext=mid,
                arrowprops=dict(arrowstyle="-|>", color="0.45", lw=2), zorder=6)

    ax.set_xlim(left, right)
    ax.set_ylim(bottom, crest[1] + 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return block, e, n


def _fig_bytes(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    _plt().close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Live slope sketch
# ---------------------------------------------------------------------------
def slope_sketch(beta, ky, slope=None, fs=None, result=None, record_name=None):
    """PNG bytes of the slope with inputs and results written on it.

    slope : dict with c, phi, gamma, z, beta, dw (or None when ky was typed in)
    result: dict from newmark_both_polarities (or None when no record yet)
    """
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    _draw_slope(ax, beta, z=slope["z"] if slope else None,
                dw=slope.get("dw") if slope else None, colour=block_colour(fs))

    # inputs (top left)
    if slope:
        dw_txt = "dry" if slope.get("dw") is None else f"{slope['dw']:g} m"
        inp = (f"INPUT\nc' = {slope['c']:g} kPa\nφ' = {slope['phi']:g}°\n"
               f"γ = {slope['gamma']:g} kN/m³\nz = {slope['z']:g} m\n"
               f"β = {slope['beta']:g}°\ndw = {dw_txt}")
    else:
        inp = f"INPUT\nky = {ky:.3f} g\n(entered directly)\nβ = {beta:g}° (sketch only)"
    ax.text(0.01, 0.98, inp, transform=ax.transAxes, va="top", ha="left",
            fontsize=9, color=TEXT, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="0.75"))

    # outputs (top right)
    lines = ["OUTPUT"]
    if fs is not None:
        lines.append(f"FS = {fs:.3f}")
    if ky is not None and np.isfinite(ky):
        lines.append(f"ky = {ky:.3f} g")
    else:
        lines.append("ky: FS ≤ 1, slope fails")
    if result is not None:
        lines += [f"D max = {result['D_max_cm']:.2f} cm",
                  f"v max = {result['v_max_cms']:.1f} cm/s",
                  f"polarity {result['governing_polarity']}"]
        if record_name:
            lines.append(record_name[:24])
    elif ky is not None and np.isfinite(ky):
        lines.append("D: upload a record")
    ax.text(0.99, 0.20, "\n".join(lines), transform=ax.transAxes, va="bottom", ha="right",
            fontsize=9, color=TEXT, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f7f7f7", ec=block_colour(fs), lw=2))
    return _fig_bytes(fig)


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------
def sliding_animation(rec, ky, beta, slope=None, fs=None, n_frames=80, fps=10):
    """GIF bytes: block sliding on the slope with a, v and D growing in time.

    Uses the governing polarity, as in the Time histories plot.
    """
    plt = _plt()
    from matplotlib.animation import FuncAnimation, PillowWriter

    both = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
    sign = 1.0 if both["governing_polarity"] == "+" else -1.0
    res = nt.newmark_rigid(sign * rec["acc_g"], rec["dt"], ky)
    t, a, v, d = res["time"], res["acc_g"], res["v_rel_cms"], res["d_rel_cm"]
    d_final = float(d[-1])

    # exaggerate the movement so the final slide is about 2 drawing units
    scale = 2.0 / d_final if d_final > 1e-6 else 0.0

    colour = block_colour(fs)
    fig = plt.figure(figsize=(7.2, 9.0))
    gs = fig.add_gridspec(4, 1, height_ratios=[3.6, 1, 1, 1], hspace=0.38,
                          left=0.11, right=0.97, top=0.96, bottom=0.06)
    ax0 = fig.add_subplot(gs[0])
    block, e, n = _draw_slope(ax0, beta, z=slope["z"] if slope else None,
                              dw=slope.get("dw") if slope else None, colour=colour)
    title = ax0.set_title("", fontsize=11, loc="left")
    label = ax0.text(0.01, 0.97, "", transform=ax0.transAxes, va="top", fontsize=10,
                     family="monospace")
    if scale:
        ax0.text(0.99, 0.97, "block movement exaggerated", transform=ax0.transAxes,
                 va="top", ha="right", fontsize=8, color="0.4")

    axs = [fig.add_subplot(gs[i]) for i in (1, 2, 3)]
    series = [(a, "a (g)"), (v, "v rel (cm/s)"), (d, "D (cm)")]
    live, cursors = [], []
    for ax, (y, name) in zip(axs, series):
        ax.plot(t, y, color="0.85", lw=0.6)
        ln, = ax.plot([], [], color="0.15" if ax is axs[0] else colour, lw=0.9)
        live.append(ln)
        cursors.append(ax.axvline(0, color="0.3", lw=1))
        ax.set_ylabel(name, fontsize=9)
        ax.set_xlim(t[0], t[-1])
        ax.grid(True, ls=":", lw=0.5)
        ax.tick_params(labelsize=8)
    axs[0].axhline(ky, color="#b23a3a", ls="--", lw=1)
    axs[0].text(t[-1], ky, f"ky = {ky:.3f} g ", color="#b23a3a", fontsize=8,
                ha="right", va="bottom")
    axs[1].set_ylim(0, max(v.max() * 1.15, 1e-3))
    axs[2].set_ylim(0, max(d.max() * 1.15, 1e-3))
    axs[2].set_xlabel("Time (s)", fontsize=9)

    idx = np.linspace(1, len(t) - 1, n_frames).astype(int)
    idx = np.concatenate([idx, np.full(fps, len(t) - 1)])     # hold the last frame 1 s

    def update(k):
        i = idx[k]
        for ln, (y, _) in zip(live, series):
            ln.set_data(t[:i + 1], y[:i + 1])
        for c in cursors:
            c.set_xdata([t[i], t[i]])
        block.set_xy(_block_xy(e, n, BLOCK_T0 - d[i] * scale))
        state = "SLIDING" if v[i] > 0 else "at rest"
        label.set_text(f"{state}\nD = {d[i]:.2f} cm")
        title.set_text(f"{rec['name']}   t = {t[i]:.2f} s")
        return [block, label, title, *live, *cursors]

    anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
    path = os.path.join(tempfile.mkdtemp(), "anim.gif")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=75)
    plt.close(fig)
    with open(path, "rb") as f:
        return f.read()
