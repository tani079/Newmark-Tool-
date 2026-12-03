"""
live_figures.py
Live pictures for the Newmark app. They are redrawn from the current inputs:

  slope_sketch(...)      the slope, slip plane, water table and block, with
                         the inputs and results written on the picture
  live_animation_html(...) animation that runs in the browser: the block
                         slides down the slope while a(t), v_rel(t) and D(t)
                         are drawn (Play / Pause / time slider)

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
# Animation in the browser (HTML + JavaScript, no waiting on the server)
# ---------------------------------------------------------------------------
def live_animation_html(rec, ky, beta, slope=None, fs=None, max_points=900):
    """HTML page with a canvas animation of the governing polarity."""
    import json
    both = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
    sign = 1.0 if both["governing_polarity"] == "+" else -1.0
    res = nt.newmark_rigid(sign * rec["acc_g"], rec["dt"], ky)
    t, a, v, d = res["time"], res["acc_g"], res["v_rel_cms"], res["d_rel_cm"]

    # thin the series for the browser, keeping the peaks of a(t)
    step = max(1, int(math.ceil(len(t) / max_points)))
    keep = np.arange(0, len(t), step)
    if step > 1:
        peaks = [i + int(np.argmax(np.abs(a[i:i + step]))) for i in keep]
        keep = np.unique(np.concatenate([keep, peaks, [len(t) - 1]]))
    r = lambda x: [round(float(y), 5) for y in x[keep]]

    wl = None
    if slope and slope.get("dw") is not None and slope.get("z"):
        wl = min(slope["dw"] / slope["z"], 1.6)
    data = {"t": r(t), "a": r(a), "v": r(v), "d": r(d), "ky": float(ky),
            "beta": float(beta), "wl": wl, "colour": block_colour(fs),
            "name": rec["name"], "pol": both["governing_polarity"],
            "D": float(d[-1]), "vmax": float(res["v_max_cms"])}
    return _HTML.replace("__DATA__", json.dumps(data))


_HTML = r"""
<div id="wrap" style="font-family:sans-serif;color:#333">
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px">
    <button id="play" style="padding:5px 14px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer">&#9654; Play</button>
    <button id="restart" style="padding:5px 10px;border:1px solid #888;border-radius:6px;background:#fff;cursor:pointer">&#8634; Restart</button>
    <label style="font-size:13px">Speed
      <select id="speed"><option value="0.5">0.5&times;</option><option value="1" selected>1&times;</option>
      <option value="2">2&times;</option><option value="4">4&times;</option></select></label>
    <input id="slider" type="range" min="0" max="1000" value="0" style="flex:1;min-width:150px">
    <span id="clock" style="font-family:monospace;font-size:13px;min-width:70px;text-align:xR"></span>
  </div>
  <canvas id="scene" style="width:100%;height:280px;display:block"></canvas>
  <canvas id="plots" style="width:100%;height:330px;display:block"></canvas>
</div>
<script>
const D = __DATA__;
const N = D.t.length, T = D.t[N-1];
const scene = document.getElementById('scene'), plots = document.getElementById('plots');
const btn = document.getElementById('play'), slider = document.getElementById('slider');
const clock = document.getElementById('clock'), speedSel = document.getElementById('speed');
let time = 0, playing = false, last = null;

function fit(c){ const r = window.devicePixelRatio||1, w = c.clientWidth, h = c.clientHeight;
  c.width = w*r; c.height = h*r; const g = c.getContext('2d'); g.setTransform(r,0,0,r,0,0); return [g,w,h]; }
function idxAt(tt){ let lo=0, hi=N-1; while(hi-lo>1){ const m=(lo+hi)>>1; if(D.t[m]<=tt) lo=m; else hi=m; } return lo; }

// ---- slope scene, same geometry as the static picture
const b = D.beta*Math.PI/180, e=[Math.cos(b),Math.sin(b)], n=[Math.sin(b),-Math.cos(b)];
const L=10, DS=1.3, BW=1.8, T0=5.6, scale = D.D>1e-6 ? 2.0/D.D : 0;
const crest=[e[0]*L,e[1]*L], xL=-4, xR=crest[0]+4, yB=-DS/Math.cos(b)-1.5, yT=crest[1]+1.6;
const P=(t,off)=>[e[0]*t+n[0]*off, e[1]*t+n[1]*off];

function drawScene(i){
  const [g,w,h] = fit(scene);
  const s = Math.min(w/(xR-xL), h/(yT-yB)), ox=(w-s*(xR-xL))/2;
  const X=x=>ox+(x-xL)*s, Y=y=>h-(y-yB)*s;
  const line=(p,q)=>{g.beginPath();g.moveTo(X(p[0]),Y(p[1]));g.lineTo(X(q[0]),Y(q[1]));g.stroke();};
  g.clearRect(0,0,w,h);
  g.fillStyle='#e8dcc4'; g.beginPath();
  [[xL,yB],[xL,0],[0,0],crest,[xR,crest[1]],[xR,yB]].forEach((p,k)=>k?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));
  g.fill();
  g.strokeStyle='#b8a27a'; g.lineWidth=2.5; g.beginPath(); g.moveTo(X(xL),Y(0)); g.lineTo(X(0),Y(0));
  g.lineTo(X(crest[0]),Y(crest[1])); g.lineTo(X(xR),Y(crest[1])); g.stroke();
  if(D.wl!==null){ g.strokeStyle='#2f7fc1'; g.lineWidth=2; g.setLineDash([]); line(P(0.9,DS*D.wl),P(L-0.1,DS*D.wl)); }
  g.strokeStyle='#222'; g.lineWidth=1.6; g.setLineDash([7,5]); line(P(0.6,DS),P(L-0.3,DS)); g.setLineDash([]);
  // start position (faint)
  const blk=t0=>[P(t0,DS),P(t0+BW,DS),P(t0+BW,0),P(t0,0)];
  const poly=(pts)=>{g.beginPath(); pts.forEach((p,k)=>k?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1]))); g.closePath();};
  if(scale){ g.strokeStyle='#999'; g.setLineDash([3,3]); g.lineWidth=1; poly(blk(T0)); g.stroke(); g.setLineDash([]); }
  g.fillStyle=D.colour; g.strokeStyle='#000'; g.lineWidth=1.3; poly(blk(T0 - D.d[i]*scale)); g.fill(); g.stroke();
  const sliding = D.v[i] > 0;
  g.font='bold 15px sans-serif'; g.fillStyle = sliding ? '#c0392b' : '#555';
  g.fillText(sliding ? 'SLIDING' : 'at rest', 12, 22);
  g.font='14px monospace'; g.fillStyle='#222';
  g.fillText('D = '+D.d[i].toFixed(2)+' cm', 12, 42);
  g.fillText('a = '+(D.a[i]>=0?'+':'')+D.a[i].toFixed(3)+' g', 12, 60);
  g.font='12px sans-serif'; g.fillStyle='#777'; g.textAlign='right';
  g.fillText(D.name+'  ·  polarity '+D.pol+(scale?'  ·  movement exaggerated':''), w-10, 18);
  g.textAlign='left';
}

// ---- a, v, D plots
const series=[['a (g)',D.a,'#222'],['v rel (cm/s)',D.v,D.colour],['D (cm)',D.d,D.colour]];
function drawPlots(i){
  const [g,w,h] = fit(plots); g.clearRect(0,0,w,h);
  const L0=92, R0=12, ph=(h-30)/3;
  series.forEach(([lab,y,col],k)=>{
    const y0=k*ph+6, y1=y0+ph-18;
    let lo=Math.min(...y), hi=Math.max(...y); if(k===0){lo=Math.min(lo,-D.ky);hi=Math.max(hi,D.ky);} if(k>0) lo=0;
    if(hi-lo<1e-9) hi=lo+1; const pad=(hi-lo)*0.08; lo-= k===0?pad:0; hi+=pad;
    const X=t=>L0+(t/T)*(w-L0-R0), Y=v=>y1-(v-lo)/(hi-lo)*(y1-y0);
    g.strokeStyle='#ddd'; g.lineWidth=1; g.strokeRect(L0,y0,w-L0-R0,y1-y0);
    if(k===0){ g.strokeStyle='#b23a3a'; g.setLineDash([5,4]); g.beginPath(); g.moveTo(L0,Y(D.ky)); g.lineTo(w-R0,Y(D.ky)); g.stroke(); g.setLineDash([]);
      g.fillStyle='#b23a3a'; g.font='11px sans-serif'; g.textAlign='right'; g.fillText('ky = '+D.ky.toFixed(3)+' g', w-R0-4, Y(D.ky)-4); g.textAlign='left'; }
    const path=(n0,n1,c,lw)=>{g.strokeStyle=c; g.lineWidth=lw; g.beginPath(); for(let j=n0;j<=n1;j++){ j===n0?g.moveTo(X(D.t[j]),Y(y[j])):g.lineTo(X(D.t[j]),Y(y[j])); } g.stroke();};
    path(0,N-1,'#e2e2e2',1); path(0,i,col,1.3);
    g.strokeStyle='#555'; g.lineWidth=1; g.beginPath(); g.moveTo(X(D.t[i]),y0); g.lineTo(X(D.t[i]),y1); g.stroke();
    g.fillStyle='#333'; g.font='12px sans-serif'; g.fillText(lab, 4, (y0+y1)/2+4);
    g.fillStyle='#888'; g.font='10px sans-serif'; g.textAlign='right'; g.fillText(hi.toFixed(hi<1?2:1), L0-4, y0+10); g.fillText(lo.toFixed(lo>-1&&lo<1?2:1), L0-4, y1); g.textAlign='left';
    if(k===2){ g.fillStyle='#666'; [0,0.25,0.5,0.75,1].forEach(f=>{ g.fillText((f*T).toFixed(1), X(f*T)-8, y1+13); }); g.fillText('Time (s)', (w+L0)/2-20, y1+26); }
  });
}

function render(){ const i=idxAt(time); drawScene(i); drawPlots(i);
  slider.value=Math.round(time/T*1000); clock.textContent='t = '+time.toFixed(2)+' s'; }
function tick(ts){ if(!playing){last=null;return;} if(last!==null){ time+=(ts-last)/1000*parseFloat(speedSel.value); }
  last=ts; if(time>=T){time=T; playing=false; btn.innerHTML='&#9654; Play';} render(); if(playing) requestAnimationFrame(tick); }
btn.onclick=()=>{ if(time>=T) time=0; playing=!playing; btn.innerHTML=playing?'&#10074;&#10074; Pause':'&#9654; Play'; if(playing) requestAnimationFrame(tick); };
document.getElementById('restart').onclick=()=>{ time=0; playing=true; btn.innerHTML='&#10074;&#10074; Pause'; last=null; requestAnimationFrame(tick); };
slider.oninput=()=>{ time=slider.value/1000*T; render(); };
window.addEventListener('resize', render);
render();
</script>
"""
