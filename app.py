import hashlib
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from locator import DeepLocator, make_synthetic_query, sift_locate

st.set_page_config(page_title="Mountain Locator", page_icon="🏔️", layout="wide")
st.title("🏔️ Mountain Locator")
st.caption("Upload a big map and a picture of a mountain; get the pixel position (row, column) of that mountain in the map.")


@st.cache_resource(show_spinner="Loading ResNet-50 weights…")
def get_deep():
    return DeepLocator()


def load(file):
    return np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Inputs")
    map_file = st.file_uploader("Map image", type=["png", "jpg", "jpeg", "tif", "tiff", "webp"])
    query_files = st.file_uploader("Mountain image(s) – several angles = better",
                                   type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
    st.header("Methods")
    use_sift = st.checkbox("SIFT + RANSAC (OpenCV)", True)
    use_deep = st.checkbox("Deep features (PyTorch)", True)

    with st.expander("SIFT settings"):
        ratio = st.slider("Lowe ratio", 0.6, 0.95, 0.78, 0.01)
        min_inl = st.slider("Min RANSAC inliers", 5, 40, 10)
        tilts = st.checkbox("Simulate other viewing angles (ASIFT-style)", True)
        clahe = st.checkbox("Contrast equalisation (CLAHE)", True)
    with st.expander("Deep settings"):
        min_frac = st.slider("Min mountain size (% of map short side)", 3, 40, 10) / 100
        max_frac = st.slider("Max mountain size (% of map short side)", 10, 80, 35) / 100
        n_scales = st.slider("Number of scales", 2, 8, 5)
        map_side = st.select_slider("Map working resolution (px, long side)", [800, 1200, 1600, 2000, 2500], 1600)
        rot_step = st.select_slider("Query rotation step (°)", [15, 30, 45, 90], 30)
        n_persp = st.slider("Random perspective views of query", 0, 24, 8)
        z_thr = st.slider("Detection z-score threshold", 2.0, 10.0, 5.0, 0.5)

if map_file is None:
    st.info("Upload a map in the sidebar to start.")
    st.stop()

map_rgb = load(map_file)
map_key = hashlib.md5(map_rgb.tobytes()).hexdigest()
H, W = map_rgb.shape[:2]
st.sidebar.caption(f"Map size: {W} × {H} px (cols × rows)")


# --------------------------------------------------------------------------- helpers
def get_index():
    key = (map_key, min_frac, max_frac, n_scales, map_side)
    if st.session_state.get("idx_key") != key:
        bar = st.progress(0.0, text="Indexing map at several scales (once per map)…")
        st.session_state["idx"] = get_deep().build_index(map_rgb, min_frac, max_frac, n_scales,
                                                         map_side, progress=lambda p: bar.progress(p))
        st.session_state["idx_key"] = key
        bar.empty()
    return st.session_state["idx"]


def run(queries):
    """Run enabled methods; queries is a list of RGB arrays. Returns dict method -> result."""
    res = {}
    if use_sift:
        t = time.time()
        best = None
        for q in queries:
            r = sift_locate(q, map_rgb, ratio, min_inl, map_max_side=3000, use_tilts=tilts, clahe=clahe)
            if best is None or r.get("inliers", 0) > best.get("inliers", 0):
                best = r
        best["time"] = time.time() - t
        res["SIFT"] = best
    if use_deep:
        t = time.time()
        d = get_deep()
        idx = get_index()
        q = d.query_descriptors(queries, rot_step=rot_step, n_persp=n_persp)
        r = d.locate(idx, q, z_thresh=z_thr)
        r["time"] = time.time() - t
        res["Deep"] = r
    return res


def annotate(res, truth=None):
    img = map_rgb.copy()
    t = max(2, max(H, W) // 400)
    if truth is not None:
        x, y = map(int, truth)
        cv2.drawMarker(img, (x, y), (0, 128, 255), cv2.MARKER_CROSS, 8 * t, t)
        cv2.circle(img, (x, y), 5 * t, (0, 128, 255), t)
    r = res.get("SIFT")
    if r and "poly" in r:
        col = (0, 255, 0) if r["found"] else (150, 150, 150)
        cv2.polylines(img, [r["poly"].astype(np.int32).reshape(-1, 1, 2)], True, col, t)
        cv2.circle(img, (int(r["x"]), int(r["y"])), 4 * t, col, -1)
    r = res.get("Deep")
    if r and "peaks" in r:
        for i, p in enumerate(r["peaks"]):
            col = (255, 0, 0) if i == 0 and r["found"] else (255, 220, 0)
            s = int(p["size"] / 2)
            cv2.rectangle(img, (int(p["x"]) - s, int(p["y"]) - s), (int(p["x"]) + s, int(p["y"]) + s),
                          col, t if i == 0 else max(1, t // 2))
            cv2.circle(img, (int(p["x"]), int(p["y"])), 4 * t, col, -1)
            cv2.putText(img, f"#{i + 1}", (int(p["x"]) + 6 * t, int(p["y"]) - 6 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, t * 0.6, col, t)
    return img


def heat_overlay(r):
    h = cv2.resize((r["heat"] * 255).astype(np.uint8), (W, H))
    c = cv2.cvtColor(cv2.applyColorMap(h, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(map_rgb, 0.45, c, 0.55, 0)


def summary_rows(res, truth=None, size=None):
    rows = []
    for name, r in res.items():
        row = {"method": name, "found": r.get("found", False)}
        if "x" in r:
            row.update(row_y=round(r["y"]), col_x=round(r["x"]))
            if truth is not None:
                err = float(np.hypot(r["x"] - truth[0], r["y"] - truth[1]))
                row.update(error_px=round(err, 1), hit=bool(err < size / 2))
        row["detail"] = r.get("message", "")
        if "inliers" in r:
            row["inliers"] = r["inliers"]
        if "z" in r:
            row["z_score"] = round(r["z"], 2)
        row["seconds"] = round(r.get("time", 0), 1)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tabs
tab_find, tab_test = st.tabs(["🔎 Find my mountain", "🧪 Self-test (does it really work?)"])

with tab_find:
    if not query_files:
        st.info("Upload one or more mountain images in the sidebar.")
        st.image(map_rgb, caption="Map", use_container_width=True)
    else:
        queries = [load(f) for f in query_files]
        cols = st.columns(min(4, len(queries)))
        for c, q, f in zip(cols, queries, query_files):
            c.image(q, caption=f.name, use_container_width=True)
        if st.button("Locate", type="primary"):
            res = run(queries)
            st.subheader("Result")
            st.dataframe(summary_rows(res), hide_index=True, use_container_width=True)
            for name, r in res.items():
                if r.get("found"):
                    st.success(f"**{name}**: row = {round(r['y'])}, column = {round(r['x'])}  "
                               f"(map is {H} rows × {W} columns)")
                else:
                    st.warning(f"**{name}**: not confidently found — {r.get('message','')}")
            st.image(annotate(res), use_container_width=True,
                     caption="Green = SIFT footprint · Red box = best deep match · Yellow = runners-up")
            if "Deep" in res and "heat" in res["Deep"]:
                st.image(heat_overlay(res["Deep"]), use_container_width=True,
                         caption="Deep-feature similarity heat-map (red = most similar)")

with tab_test:
    st.write("Cuts a random patch out of **your map**, distorts it (rotation, perspective ≈ different "
             "viewing angle, blur, brightness), and checks whether the methods find where it came from. "
             "A *hit* means the prediction is within half the patch size of the truth.")
    c1, c2, c3 = st.columns(3)
    patch_pct = c1.slider("Patch size (% of map short side)", 8, 35, 15)
    angle = c1.slider("Max rotation (°)", 0, 180, 60)
    persp = c2.slider("Perspective distortion", 0.0, 0.35, 0.12, 0.01)
    blur = c2.slider("Blur σ", 0.0, 4.0, 1.0, 0.5)
    bright = c3.slider("Brightness / contrast jitter", 0.0, 0.6, 0.25, 0.05)
    trials = c3.slider("Trials", 1, 10, 4)
    seed = st.number_input("Random seed", 0, 9999, 0)

    if st.button("Run self-test"):
        rng = np.random.default_rng(int(seed))
        size = int(patch_pct / 100 * min(H, W))
        rows, first = [], None
        prog = st.progress(0.0)
        for i in range(trials):
            q, truth = make_synthetic_query(map_rgb, rng, size, rng.uniform(-angle, angle), persp, blur, bright)
            res = run([q])
            df = summary_rows(res, truth, size)
            df.insert(0, "trial", i + 1)
            df.insert(1, "truth (row,col)", f"({truth[1]}, {truth[0]})")
            rows.append(df)
            if first is None:
                first = (q, res, truth)
            prog.progress((i + 1) / trials)
        allr = pd.concat(rows)
        st.dataframe(allr, hide_index=True, use_container_width=True)
        for m, g in allr.groupby("method"):
            st.metric(f"{m} hit rate", f"{int(g['hit'].sum())}/{len(g)}")
        q, res, truth = first
        a, b = st.columns([1, 3])
        a.image(q, caption="Trial 1 query (distorted)", use_container_width=True)
        b.image(annotate(res, truth), use_container_width=True,
                caption="Blue ✛ = ground truth · other colours = predictions")

st.divider()
with st.expander("How to read the results / limitations"):
    st.markdown("""
* **Coordinates** are in the *original* map image: `row` = pixels from the top, `col` = pixels from the left.
* **SIFT** gives a precise answer (with the footprint of your picture on the map) when enough local
  features match. Treat it as reliable when inliers ≳ 15.
* **Deep** always returns a best guess, so look at the **z-score** and the heat-map: a single sharp red
  blob is convincing; a smear is not.
* A ground-level photo of Everest and a top-down map share very little appearance, so neither method can
  be *guaranteed* to link them. Best results come from query images that show the mountain from a similar
  viewpoint to the map (satellite / shaded relief / oblique render). Uploading several views helps the deep method.
""")
