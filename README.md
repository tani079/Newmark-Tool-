# Newmark sliding-block tool (CE 665, Group 1)

Streamlit web app for rigid-block Newmark (1965) seismic slope displacement.

- `app.py` – the web page (run with `streamlit run app.py`)
- `newmark_tool.py` – all calculations
- `live_figures.py` – live slope picture and sliding animation, redrawn from the inputs
- `images/` – pictures shown in the app. Any .png/.jpg/.gif here appears in the **Pictures** tab.
  A leading number sets the order (`1_...`, `2_...`); the rest of the file name becomes the caption.
  A file named `banner.png` is shown at the top of the page.
- `records/` – optional .AT2 records offered in the sidebar
