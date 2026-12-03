"""
app.py  -  Streamlit web app for the rigid-block Newmark tool
CE 665 Term Project, Group 1

All calculations come from newmark_tool.py (same folder).
This file only builds the web page: inputs, tables, plots and pictures.

Run on your computer:   streamlit run app.py
"""

import glob
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

import live_figures as lf
import newmark_tool as nt

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(HERE, "images")
RECORD_DIR = os.path.join(HERE, "records")
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".gif", ".webp")

st.set_page_config(page_title="Newmark sliding-block tool", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def image_files():
    """All pictures in the images/ folder, sorted by file name."""
    if not os.path.isdir(IMAGE_DIR):
        return []
    files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(IMAGE_TYPES)]
    return [os.path.join(IMAGE_DIR, f) for f in sorted(files)]


def caption_from_name(path):
    """'1_newmark_animation_tabas.png' -> 'Newmark animation tabas'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    if parts and parts[0].isdigit():      # a leading number only sets the order
        parts = parts[1:]
    text = " ".join(parts).strip()
    return text[:1].upper() + text[1:]


@st.cache_data(show_spinner=False)
def load_record(name, data):
    """Read one AT2 file (given as bytes) with newmark_tool.read_at2."""
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, name)
    with open(path, "wb") as f:
        f.write(data)
    return nt.read_at2(path)


def figure_from_tool(plot_func, *args, **kwargs):
    """Run one of the tool's plot functions and return the PNG bytes."""
    path = os.path.join(tempfile.mkdtemp(), "plot.png")
    plot_func(*args, path, **kwargs)
    with open(path, "rb") as f:
        return f.read()


@st.cache_data(show_spinner=False)
def make_animation(rec, ky, beta, slope, fs):
    return lf.sliding_animation(rec, ky, beta, slope, fs)


def fmt_table(rows):
    df = pd.DataFrame(rows)
    return df.round(4)


# ---------------------------------------------------------------------------
# Header (picture on top, if one called banner.* is in images/)
# ---------------------------------------------------------------------------
banner = [p for p in image_files() if os.path.basename(p).lower().startswith("banner")]
if banner:
    st.image(banner[0])

st.title("Rigid-block Newmark sliding-block tool")
st.caption("CE 665 Geotechnical Earthquake Engineering, Group 1. "
           "Seismic slope displacement by the Newmark (1965) rigid-block method.")

# ---------------------------------------------------------------------------
# Sidebar: inputs
# ---------------------------------------------------------------------------
st.sidebar.header("1. Earthquake records")
uploads = st.sidebar.file_uploader(
    "Upload PEER NGA-West2 .AT2 files (units of g)", type=["at2", "AT2"],
    accept_multiple_files=True)

bundled = sorted(glob.glob(os.path.join(RECORD_DIR, "*.AT2")) +
                 glob.glob(os.path.join(RECORD_DIR, "*.at2")))
chosen_bundled = []
if bundled:
    names = [os.path.basename(p) for p in bundled]
    picked = st.sidebar.multiselect("...or use records stored with the app", names,
                                    default=names[:1])
    chosen_bundled = [p for p in bundled if os.path.basename(p) in picked]

st.sidebar.header("2. Slope")
mode = st.sidebar.radio("How to give the yield acceleration",
                        ["From soil parameters", "Enter ky directly"])

slope = None
ky_direct = None
if mode == "From soil parameters":
    st.sidebar.caption("Drag the sliders: the picture and results update at once.")
    c = st.sidebar.slider("Cohesion c' (kPa)", 0.0, 50.0, 5.0, 0.5)
    phi = st.sidebar.slider("Friction angle φ' (deg)", 0.0, 50.0, 30.0, 0.5)
    gamma = st.sidebar.slider("Unit weight γ (kN/m³)", 12.0, 25.0, 16.0, 0.5)
    z = st.sidebar.slider("Depth of slip plane z (m)", 0.2, 20.0, 1.0, 0.1)
    beta = st.sidebar.slider("Slope angle β (deg)", 5.0, 70.0, 35.0, 0.5)
    dry = st.sidebar.checkbox("Dry slope (no water table)", value=False)
    dw = None if dry else st.sidebar.slider("Water table depth dw (m)", 0.0, 20.0, 0.5, 0.1)
    slope = {"name": "slope", "c": c, "phi": phi, "gamma": gamma,
             "z": z, "beta": beta, "dw": dw}
else:
    ky_direct = st.sidebar.slider("Yield acceleration ky (g)", 0.005, 1.0, 0.10, 0.005,
                                  format="%.3f")
    beta_sketch = st.sidebar.slider("Slope angle β for the picture (deg)", 5.0, 70.0, 30.0, 1.0)

# ---------------------------------------------------------------------------
# Steps 1 and 2: stability
# ---------------------------------------------------------------------------
ky = None
step1 = step2 = None
error = None
if slope is not None:
    try:
        step1, step2 = nt.stability_check(slope)
        ky = step2["ky_g"]
    except ValueError as e:
        error = str(e)
else:
    ky = ky_direct
beta_draw = slope["beta"] if slope is not None else beta_sketch

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
records = []
for up in uploads or []:
    try:
        records.append(load_record(up.name, up.getvalue()))
    except ValueError as e:
        st.sidebar.error(str(e))
for p in chosen_bundled:
    try:
        with open(p, "rb") as f:
            records.append(load_record(os.path.basename(p), f.read()))
    except ValueError as e:
        st.sidebar.error(str(e))

# ---------------------------------------------------------------------------
# Page tabs
# ---------------------------------------------------------------------------
tab_res, tab_hist, tab_curve, tab_pics, tab_method = st.tabs(
    ["Results", "Time histories", "D vs ky", "Pictures", "Method"])

# ---- Results ---------------------------------------------------------------
with tab_res:
    if error:
        st.error(error)

    # live picture of the slope with the inputs and the results
    if not error:
        rec_live, res_live = None, None
        if records and ky is not None and np.isfinite(ky):
            names_live = [r["name"] for r in records]
            pick_live = (st.selectbox("Record shown in the picture", names_live)
                         if len(records) > 1 else names_live[0])
            rec_live = records[names_live.index(pick_live)]
            res_live = nt.newmark_both_polarities(rec_live["acc_g"], rec_live["dt"], ky)
        st.image(lf.slope_sketch(beta_draw, ky, slope=slope,
                                 fs=step1["FS"] if step1 else None, result=res_live,
                                 record_name=rec_live["name"] if rec_live else None),
                 caption="Live picture: changes when you change the inputs. Block colour: "
                         "green = stable, orange = marginal (FS < 1.3), red = fails (FS ≤ 1). "
                         "Schematic, not to scale.")

        # animation starts by itself once a record is uploaded
        if rec_live is not None:
            st.subheader(f"Animation: {rec_live['name']}")
            if res_live["D_max_cm"] == 0:
                st.success("ky ≥ PGA: the block does not slide in this earthquake (D = 0).")
            else:
                with st.spinner("Making the animation (about 10 seconds)..."):
                    gif = make_animation(rec_live, ky, beta_draw, slope,
                                         step1["FS"] if step1 else None)
                st.image(gif)
                st.download_button("Download animation (GIF)", gif,
                                   f"newmark_{rec_live['name']}.gif", "image/gif")
        elif ky is not None and np.isfinite(ky):
            st.info("Upload an .AT2 record in the sidebar: the block will then slide "
                    "in an animation here.")

    if step1 is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Static factor of safety FS", f"{step1['FS']:.3f}")
        m2.metric("Yield acceleration ky", "—" if not np.isfinite(ky) else f"{ky:.3f} g")
        m3.metric("Status", step1["status"])

        st.subheader("Step 1: Factor of safety, Eq. (1)")
        st.dataframe(fmt_table([step1]), hide_index=True)
        st.subheader("Step 2: Yield acceleration, Eqs. (2)-(3)")
        st.dataframe(fmt_table([step2]), hide_index=True)
    elif ky_direct is not None:
        st.metric("Yield acceleration ky (entered)", f"{ky_direct:.3f} g")

    st.subheader("Step 3: Newmark displacement, Eqs. (3)-(6), with benchmarks Eqs. (8)-(10)")
    if not records:
        st.info("Upload one or more .AT2 records in the sidebar to run Step 3.")
    elif ky is None or not np.isfinite(ky):
        st.warning("FS ≤ 1: the slope fails without an earthquake, so Newmark is not applicable.")
    else:
        rows = []
        for rec in records:
            gm = nt.record_parameters(rec)
            res = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
            rows.append({"record": rec["name"], "PGA (g)": gm["PGA_g"], "Ia (m/s)": gm["Ia_ms"],
                         "ky/PGA": ky / gm["PGA_g"],
                         "D+ (cm)": res["D_pos_cm"], "D- (cm)": res["D_neg_cm"],
                         "D max (cm)": res["D_max_cm"],
                         "governing": res["governing_polarity"],
                         "v max (cm/s)": res["v_max_cms"],
                         "episodes +": res["n_episodes_pos"], "episodes -": res["n_episodes_neg"],
                         **{k.replace("_cm", " (cm)"): v
                            for k, v in nt.benchmarks(ky, gm["PGA_g"], gm["Ia_ms"]).items()}})
        df = fmt_table(rows)
        st.dataframe(df, hide_index=True)
        st.download_button("Download Step 3 table (CSV)", df.to_csv(index=False),
                           "step3_newmark_displacement.csv", "text/csv")

# ---- Time histories --------------------------------------------------------
with tab_hist:
    if not records or ky is None or not np.isfinite(ky):
        st.info("Needs at least one record and a stable slope (FS > 1).")
    else:
        names = [r["name"] for r in records]
        pick = st.selectbox("Record", names)
        rec = records[names.index(pick)]
        if ky >= np.abs(rec["acc_g"]).max():
            st.success("ky ≥ PGA: the block never slides for this record (D = 0).")
        else:
            png = figure_from_tool(nt._plot_history, rec, ky)
            st.image(png, caption="Acceleration, relative velocity and displacement "
                                  "for the governing polarity")
            st.caption("The sliding animation is on the Results tab.")

# ---- D vs ky curve ---------------------------------------------------------
with tab_curve:
    if not records:
        st.info("Upload records to draw the D vs ky curve.")
    else:
        lo, hi = st.slider("ky range (g)", 0.01, 0.60, (0.02, 0.30), 0.01)
        ky_list = list(np.round(np.linspace(lo, hi, 10), 4))
        curve = []
        for rec in records:
            for k in ky_list:
                curve.append({"record": rec["name"], "ky_g": k,
                              "D_max_cm": nt.newmark_both_polarities(
                                  rec["acc_g"], rec["dt"], k)["D_max_cm"]})
        marks = [("this slope", ky)] if ky is not None and np.isfinite(ky) else []
        png = figure_from_tool(nt._plot_ky_curve, records, curve, ky_list, marks=marks)
        st.image(png)

# ---- Pictures --------------------------------------------------------------
with tab_pics:
    pics = [p for p in image_files() if not os.path.basename(p).lower().startswith("banner")]
    if not pics:
        st.info("Put .png, .jpg or .gif files in the images/ folder and they will appear here.")
    for p in pics:
        st.image(p, caption=caption_from_name(p))
        st.write("")

# ---- Method ----------------------------------------------------------------
with tab_method:
    st.markdown(r"""
**Step 1. Factor of safety** (infinite slope, Skempton & DeLory 1957)

$$FS = \frac{c' + (\gamma z \cos^2\beta - u)\tan\phi'}{\gamma z \sin\beta\cos\beta},
\qquad u = \gamma_w (z - d_w)\cos^2\beta$$

**Step 2. Yield acceleration** (Newmark 1965)

$$k_y = (FS - 1)\sin\beta, \qquad a_y = k_y g$$

**Step 3. Sliding block.** The block slides when $s\,a(t) > a_y$. While sliding,
$\ddot u_{rel} = s\,a(t) - a_y$, integrated twice with the trapezoidal rule until the
relative velocity returns to zero. Both polarities $s = \pm 1$ are run and
$D_{N,max} = \max(D_N^+, D_N^-)$.

**Benchmarks:** Ambraseys & Menu (1988), Jibson (2007) PGA-based and
Arias-intensity-based.
""")
