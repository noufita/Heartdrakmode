# Handoff: CardioPulse — Heart Risk Streamlit App

## Overview
CardioPulse is a heart-disease-risk web app built around the included Jupyter notebook
(`heart_risk_notebook.ipynb`). It has two pages:

1. **Predictor** — the user selects symptoms and risk factors, sets age and gender, and gets a
   live heart-risk score with a model-driven prediction.
2. **Dashboard** — exploratory data analysis of the training dataset plus the trained model's
   performance (accuracy, precision/recall/f1, confusion matrix).

The goal of this handoff is to **recreate this design as a real Streamlit (Python) app** that
loads/trains the model from the notebook and serves predictions. The bundled HTML file is a
**design reference** (a clickable prototype showing the intended look and behavior) — it is not
production code to ship. Reproduce its layout, colors, and interactions using Streamlit's own
widgets and styling (plus a little custom CSS where noted).

## Source notebook → what to build
The notebook (`heart_risk_notebook.ipynb`) does:
- Loads `heart_disease_risk_dataset_earlymed.csv` (**70,000 rows, 19 raw columns**, no missing values).
- Casts all columns to int.
- EDA: Heart_Risk distribution, Age histogram + boxplot, correlation heatmap, Smoking×Risk,
  Age×Risk boxplot, Gender pie.
- **Feature engineering** (do this in the app too):
  - `Symptom_Count` = sum of the 8 symptom columns.
  - `Risk_Factor_Count` = sum of the 8 risk-factor columns.
  - `Age_Group` = `pd.cut(Age, bins=[0,40,60,100], labels=["Young","Middle","Senior"])` → mapped to `{Young:0, Middle:1, Senior:2}`.
  - Final feature matrix = **21 features** (19 raw minus target, plus the 3 engineered → 21).
- Train/test split: `test_size=0.2, random_state=42` → 56,000 train / 14,000 test (≈balanced: 6,998 / 7,002).
- `StandardScaler` on features (used for Logistic Regression).
- Trains **3 models** with these measured results:
  | Model | Accuracy | precision/recall/f1 |
  |---|---|---|
  | Logistic Regression (`max_iter=1000`, on scaled X) | **99.18%** | 0.99 / 0.99 / 0.99 |
  | Decision Tree (`random_state=42`) | **98.80%** | 0.99 / 0.99 / 0.99 |
  | Random Forest (`n_estimators=100, random_state=42`) | **99.29%** (best) | 0.99 / 0.99 / 0.99 |

**Implementation note:** the HTML prototype computes risk with a transparent logistic *heuristic*
for demo purposes. In the real app, replace that with the **actual fitted model**: train once and
cache (`@st.cache_resource`), persist with `joblib`, and call `model.predict_proba(X)[:,1]` on the
engineered + scaled feature row built from the user's inputs. The displayed accuracy and confusion
matrix should come from evaluating the selected model on the held-out test set.

## Fidelity
**High-fidelity.** Final colors, typography, spacing, and interactions are specified below.
Recreate the UI faithfully; where Streamlit's default widgets differ visually, get as close as
practical with `st.markdown(..., unsafe_allow_html=True)` / a small CSS block.

## Screens / Views

### Shared shell
- App is a centered card, `max-width: 1240px`, white background, `border-radius: 22px`,
  shadow `0 24px 60px -30px rgba(120,40,30,.42)`, on a warm cream page background
  `oklch(0.975 0.014 60)` (≈ `#FAF4EF`).
- Top "browser chrome" bar: three traffic-light dots (`#f06a5a`, `#f4c152`, `#5fc081`) and a pill
  reading `localhost:8501 · CardioPulse`. (Optional cosmetic touch — Streamlit already runs on 8501.)
- **Two-column layout:** a fixed **268px sidebar** (left) + flexible main area.

### Sidebar (persistent on both pages)
- **Brand:** 42×42 rounded-square (`13px` radius) in primary coral with a white heart icon
  (gently *pulsing* — heartbeat scale animation). Title "CardioPulse" (Nunito 900, 19px),
  subtitle "Heart Risk Predictor" (Nunito 700, 11px, muted).
- **Nav** (maps to `st.sidebar.radio` or custom buttons): **Predictor**, **Dashboard**,
  "About model". Active item: coral background, white text, `11px` radius. Inactive: muted text.
- **Model picker:** label "MODEL" (uppercase, 12px, muted). Three full-width buttons — Logistic
  Regression / Decision Tree / Random Forest — each showing its accuracy on the right
  (`99.18%`, `98.80%`, `99.29%`). Selected = coral fill + white text + 2px coral border;
  unselected = white fill, 2px border `oklch(0.90 0.02 40)`. (Streamlit: `st.sidebar.radio`.)
- **Age:** label "AGE" + the live value in coral (Nunito 900, 18px); a range slider 18–90,
  accent color coral. (Streamlit: `st.sidebar.slider("Age", 18, 90, 58)`.)
- **Gender:** two buttons "Female" / "Male" (selected = coral). Encoded `Female=0, Male=1`.
  (Streamlit: `st.sidebar.radio` horizontal, or `segmented_control`.)
- Footer note card: "Demo model trained on 70,000 records · for educational use, not medical advice."

### Page 1 — Predictor
- Heading "Check your heart risk" (Nunito 900, 30px) + muted subtitle.
- **Symptoms card** (white, 1px border `oklch(0.91 0.02 40)`, `18px` radius, 20–22px padding):
  title "♥ Symptoms · tap to toggle", then 8 pill toggles (multi-select):
  Chest Pain, Shortness of Breath, Fatigue, Palpitations, Dizziness, Swelling,
  Pain in Arms/Jaw/Back, Cold Sweats / Nausea.
  Active pill = coral fill, white text, small ♥ prefix; inactive = white, 2px border, dark text.
  Pills are `999px` radius, `9px 14px` padding, Nunito 700 13px.
  (Streamlit: `st.pills(..., selection_mode="multi")` or a grid of checkboxes.)
- **Risk factors card** (same styling): 8 pill toggles —
  High Blood Pressure, High Cholesterol, Diabetes, Smoking, Obesity, Sedentary Lifestyle,
  Family History, Chronic Stress.
- **Result card** (gradient `linear-gradient(135deg, soft, #fff)`): on the left a **ring gauge**
  — a 158px conic-gradient circle (`conic-gradient(<color> <pct*3.6deg>, track 0)`) with a 118px
  white inner circle showing the **risk %** big (Nunito 900, 40px) and "RISK SCORE" beneath.
  On the right: a *pulsing* heart + the **risk label**, a one-line explanation, and four small
  stat tiles — `Symptom_Count`, `Risk_Factor_Count`, `Age_Group`, and the active model's
  short name + accuracy.

#### Risk levels (drive ring color + label + copy)
The prototype thresholds the probability `p`:
- `p < 0.35` → **Low Risk**, green `oklch(0.60 0.13 150)`, "No urgent indicators detected. Keep up healthy habits."
- `0.35 ≤ p < 0.65` → **Moderate Risk**, amber `oklch(0.68 0.16 65)`, "Some risk factors present — worth monitoring and a check-up."
- `p ≥ 0.65` → **High Risk**, coral `oklch(0.62 0.19 25)`, "Multiple indicators suggest elevated risk. Consult a clinician."

(Use the same thresholds on the **real model's** `predict_proba`.)

### Page 2 — Dashboard
- Heading "Dataset & model analytics" + filename subtitle. Three summary tiles: **70,000** records,
  **21** features, **0** missing.
- **Chart grid (3 columns):** these mirror the notebook's EDA — rebuild as real charts (the
  prototype uses simple CSS bars; in Streamlit use `st.bar_chart` / `matplotlib` / `plotly` /
  `seaborn` from the actual dataframe):
  1. **Heart Risk distribution** — bar, No Risk ≈ 35,012 vs At Risk ≈ 34,988.
  2. **Age distribution** — histogram.
  3. **Gender split** — pie, Male 50.8% / Female 49.2%.
  4. **Mean risk by age group** — bar (Young 0.31, Middle 0.52, Senior 0.69).
  5. **Smoking vs Heart Risk** — grouped bars (No risk / At risk per group).
  6. **Correlation heatmap** — coolwarm, 6×6 subset (Symptom_Count, Risk_Factor_Count, Age,
     Chest_Pain, High_BP, Heart_Risk). In production show the full `df.corr()` heatmap from the notebook.
- **Model performance panel** (gradient card): model toggle row (LogReg / Tree / RF), big
  **accuracy** number (Nunito 900, 52px, coral) + "accuracy · 14,000 test", precision/recall/f1
  (0.99 each), and a **2×2 confusion matrix** (diagonal cells coral/white, off-diagonal light).
  Confusion matrices from the notebook (TN, FP / FN, TP):
  - Logistic Regression: `[[6940, 58], [57, 6945]]`
  - Decision Tree: `[[6912, 86], [82, 6920]]`
  - Random Forest: `[[6949, 49], [51, 6951]]`
  (Compute these live from `sklearn.metrics.confusion_matrix` in the real app.)

## Interactions & Behavior
- **Sidebar nav** switches the main area between Predictor and Dashboard (Streamlit page state / `st.session_state`).
- **Live prediction:** any change to symptoms, risk factors, age, gender, or selected model
  recomputes the risk score, ring gauge, label, copy, and stat tiles immediately
  (Streamlit reruns on every widget change — no submit button needed; an optional "Predict" button is fine).
- **Model toggle** (sidebar or dashboard) changes which model produces the prediction and which
  accuracy/confusion-matrix is shown.
- **Heart pulse animation:** the brand heart and the result heart use a heartbeat scale keyframe
  (`scale 1 → 1.18 → 1 → 1.12 → 1` over ~1.2–1.5s, infinite). Implement via injected CSS `@keyframes`.
- Pill hover/active: subtle `transition: all .15s`.

## State Management
Streamlit `st.session_state` keys (the prototype's state):
- `page`: `"predict" | "dashboard"`
- `model`: `"LogReg" | "Tree" | "RF"` (default `RF`)
- `age`: int, default 58
- `gender`: 0 (F) / 1 (M), default 1
- `sym`: dict of 8 booleans (symptom columns)
- `risk`: dict of 8 booleans (risk-factor columns)
Derived each run: `Symptom_Count`, `Risk_Factor_Count`, `Age_Group`, the feature row, and the prediction.

Data/model loading: cache the dataframe (`@st.cache_data`) and the trained models + scaler
(`@st.cache_resource`) so they're built once per session.

## Design Tokens
Colors (oklch — hex approximations in parentheses):
- Primary coral `oklch(0.62 0.19 25)` (≈ `#E0524A`)
- Primary light `oklch(0.70 0.16 30)` (≈ `#EE7B5F`)
- Ink/text `oklch(0.32 0.03 30)` (≈ `#463A36`)
- Muted `oklch(0.55 0.02 40)` (≈ `#857871`)
- Soft surface `oklch(0.96 0.025 35)` (≈ `#F7ECE6`)
- Border `oklch(0.91 0.02 40)` (≈ `#E8DED8`)
- Page bg `oklch(0.985 0.012 60)` (≈ `#FBF7F2`)
- Green (low) `oklch(0.60 0.13 150)`, Amber (moderate) `oklch(0.68 0.16 65)`
- Heatmap: coolwarm — positive→coral (hue 25), negative→blue (hue 250), intensity ∝ |corr|

Typography: **Nunito** (Google Fonts), weights 400/600/700/800/900. Sizes used: 30/27 (headings),
19/16/15 (titles), 13–14 (body/buttons), 10–12 (labels). Big numerics 40–52px / weight 900.

Radii: cards `16–22px`, buttons/tiles `10–14px`, pills `999px`.
Shadow (app card): `0 24px 60px -30px rgba(120,40,30,.42)`.

## Assets
- **Heart icon:** inline SVG path
  `M12 21s-1.45-1.32-3.6-3.3C5.4 15.36 2 12.28 2 8.5 2 6 4 4 6.5 4c1.74 0 3.04.81 3.91 2.09L12 7.6l1.59-1.51C14.46 4.81 15.76 4 17.5 4 20 4 22 6 22 8.5c0 3.78-3.4 6.86-6.4 9.2C13.45 19.68 12 21 12 21z`
  (a standard heart; reuse for brand + result). Diamond/▦ glyphs used as small nav/section marks.
- **Font:** Nunito via Google Fonts.
- **Dataset:** `heart_disease_risk_dataset_earlymed.csv` (not included — user must provide; the
  notebook reads it from `/content/`).
- No raster images — all visuals are CSS/SVG.

## Files
- `Heart Risk App.dc.html` — the design prototype. Open it in a browser (keep `support.js`
  alongside it) to interact with the reference UI.
- `support.js` — runtime required to render the prototype locally.
- `heart_risk_notebook.ipynb` — the source ML notebook (data prep, feature engineering, 3 models).

## Quick start (a working starter app IS included)
This bundle ships a ready-to-run Streamlit implementation — `app.py`, `model.py`,
`requirements.txt`, and `.streamlit/config.toml`. It trains the real 3 models from the notebook
and serves live predictions matching this design. To run:
```
pip install -r requirements.txt
# put heart_disease_risk_dataset_earlymed.csv in this folder
streamlit run app.py
```
The starter is intentionally close to the prototype but uses native Streamlit widgets; treat the
HTML reference as the visual target and refine styling (pills, ring gauge, heartbeat) as desired.

### Dark mode + 3D beating heart  (`app_dark.py`)
A second app is included: `app_dark.py` + `heart.py`. It's the dark-themed variant with a live
**3D anatomical heart** (Three.js, embedded via `st.components.v1.html`) that beats faster and
glows green → amber → red as the predicted risk rises. Run it with:
```
streamlit run app_dark.py
```
- `heart.py` exposes `heart_html(prob, height)` — it returns a self-contained Three.js snippet
  whose beat rate and emissive color are driven by the probability passed in from Python.
  On every Streamlit rerun (any input change) the component is re-rendered with the new `prob`.
- Three.js loads from CDN (`cdnjs … three.js/r128`), so this page needs internet access. To run
  fully offline, vendor `three.min.js` locally and point the `<script src>` in `heart.py` at it.
- Both apps share the same `model.py` (data, feature engineering, trained models) — no duplication.

## Suggested Streamlit structure
```
app.py                 # UI: sidebar, Predictor page, Dashboard page
model.py               # load_data(), train_models() -> {models, scaler, metrics, confusion}
requirements.txt       # streamlit, pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, plotly
heart_disease_risk_dataset_earlymed.csv
```
Inject the coral theme via a `.streamlit/config.toml` (`primaryColor="#E0524A"`,
`backgroundColor`, `secondaryBackgroundColor`, `font`) plus a small custom-CSS block for the
pills, ring gauge, and heartbeat animation.
