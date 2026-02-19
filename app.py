"""
app.py — California House Price Prediction | Streamlit Web Application
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import fetch_california_housing

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join("models", "best_model.pkl")
METRICS_PATH = os.path.join("artifacts", "model_metrics.json")

FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

FEATURE_LABELS = {
    "MedInc":     "Median Income (×$10K)",
    "HouseAge":   "House Age (years)",
    "AveRooms":   "Avg Rooms per Household",
    "AveBedrms":  "Avg Bedrooms per Household",
    "Population": "Block Population",
    "AveOccup":   "Avg Household Members",
    "Latitude":   "Latitude",
    "Longitude":  "Longitude",
}

FEATURE_RANGES = {
    "MedInc":     (0.5,  15.0,   3.87, 0.1),
    "HouseAge":   (1.0,  52.0,   28.0, 1.0),
    "AveRooms":   (1.0,  15.0,    5.4, 0.1),
    "AveBedrms":  (0.5,   5.0,   1.10, 0.05),
    "Population": (3.0, 3500.0, 1425.0, 10.0),
    "AveOccup":   (1.0,  10.0,   3.07, 0.1),
    "Latitude":   (32.5,  42.0,  35.6, 0.1),
    "Longitude":  (-124.0, -114.0, -119.6, 0.1),
}

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0e1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #141821 100%);
        border-right: 1px solid #2d3748;
    }

    /* Prediction card */
    .price-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 32px;
        text-align: center;
        margin: 16px 0;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .price-card h1 {
        color: white;
        font-size: 3rem;
        font-weight: 800;
        margin: 8px 0;
    }
    .price-card p {
        color: rgba(255,255,255,0.85);
        font-size: 1rem;
        margin: 0;
    }

    /* Metric cards */
    .metric-card {
        background: #1a1f2e;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-card h2 { color: #667eea; font-size: 2rem; margin: 4px 0; }
    .metric-card p  { color: #a0aec0; font-size: 0.85rem; margin: 0; }

    /* Section header */
    .section-header {
        color: #e2e8f0;
        font-size: 1.3rem;
        font-weight: 600;
        border-left: 4px solid #667eea;
        padding-left: 12px;
        margin: 24px 0 16px 0;
    }

    /* Badge */
    .badge {
        display: inline-block;
        background: #2d3748;
        color: #a0aec0;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        margin: 2px;
    }

    /* Hide footer */
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ──────────────────────────────────────────────────────────

def _train_fresh_model():
    """Train XGBoost pipeline from scratch using the current sklearn version."""
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from xgboost import XGBRegressor
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.columns = FEATURE_NAMES + ["MedHouseVal"]

    X = df[FEATURE_NAMES]
    y = df["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBRegressor(n_estimators=100, random_state=42, verbosity=0)),
    ])
    pipeline.fit(X_train, y_train)

    # Save the freshly trained model & metrics
    os.makedirs("models",    exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    y_pred = pipeline.predict(X_test)
    metrics = {
        "best_model": "XGBoost",
        "all_metrics": {
            "XGBoost": {
                "MAE":  round(float(mean_absolute_error(y_test, y_pred)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
                "R2":   round(float(r2_score(y_test, y_pred)), 4),
            }
        },
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    return pipeline


@st.cache_resource(show_spinner="⚙️ Loading model... (first run may take ~30 seconds)")
def load_model():
    """Load the saved model, or train a fresh one if incompatible/missing."""
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            # Quick sanity-check predict to catch version mismatch
            test_df = pd.DataFrame(
                [[3.87, 28.0, 5.4, 1.1, 1425.0, 3.07, 35.6, -119.6]],
                columns=FEATURE_NAMES,
            )
            model.predict(test_df)
            return model
        except Exception:
            pass  # Fall through and retrain
    return _train_fresh_model()


@st.cache_data
def load_metrics():
    """Load model metrics from JSON."""
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    """Load the raw California Housing dataset."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.columns = FEATURE_NAMES + ["MedHouseVal"]
    return df


def predict_price(model, feature_values: list) -> float:
    """Run prediction and return price in USD."""
    input_df = pd.DataFrame([feature_values], columns=FEATURE_NAMES)
    prediction = model.predict(input_df)[0]
    return round(float(prediction) * 100_000, 2)


# ── Sidebar — Input Panel ─────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.markdown("## 🏡 Enter Property Details")
    st.sidebar.markdown(
        "<p style='color:#a0aec0; font-size:0.82rem; margin-top:-8px;'>"
        "Adjust the sliders below to describe the neighbourhood. "
        "The model will instantly estimate the house price.</p>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")

    inputs = {}

    # ── Section 1: Income & Economy ──────────────────────────────
    st.sidebar.markdown("#### 💰 Income & Economy")

    inputs["MedInc"] = st.sidebar.slider(
        "Median Household Income",
        min_value=0.5, max_value=15.0, value=3.87, step=0.1,
        help="Average yearly income of households in the area (in $10,000s). "
             "e.g. 5.0 means ~$50,000/year. Higher income → higher house prices.",
    )
    st.sidebar.caption(f"≈ ${inputs['MedInc']*10000:,.0f} / year")

    st.sidebar.markdown("---")

    # ── Section 2: Housing Details ────────────────────────────────
    st.sidebar.markdown("#### 🏠 Housing Details")

    inputs["HouseAge"] = st.sidebar.slider(
        "House Age (years)",
        min_value=1.0, max_value=52.0, value=28.0, step=1.0,
        help="How old is the house? 1 = brand new, 52 = very old (built ~1940s). "
             "Newer houses tend to be priced higher.",
    )

    inputs["AveRooms"] = st.sidebar.slider(
        "Average Rooms per House",
        min_value=1.0, max_value=15.0, value=5.4, step=0.1,
        help="Average number of total rooms (bedrooms + living rooms + kitchen etc.) "
             "per household in the area. A typical family home has 5–7 rooms.",
    )

    inputs["AveBedrms"] = st.sidebar.slider(
        "Average Bedrooms per House",
        min_value=0.5, max_value=5.0, value=1.10, step=0.05,
        help="Average number of bedrooms per household in the area. "
             "Typical values are 1–3. Should be less than total rooms.",
    )

    st.sidebar.markdown("---")

    # ── Section 3: Neighbourhood Population ──────────────────────
    st.sidebar.markdown("#### 👥 Neighbourhood")

    inputs["Population"] = st.sidebar.slider(
        "Block Population",
        min_value=3.0, max_value=3500.0, value=1425.0, step=10.0,
        help="Total number of people living in the block group (neighbourhood). "
             "A small quiet area has ~500, a dense city block can have 3000+.",
    )

    inputs["AveOccup"] = st.sidebar.slider(
        "Average People per Household",
        min_value=1.0, max_value=10.0, value=3.07, step=0.1,
        help="How many people live in each house on average? "
             "A family of 4 would enter 4.0. Most areas are between 2–4.",
    )

    st.sidebar.markdown("---")

    # ── Section 4: Location ───────────────────────────────────────
    st.sidebar.markdown("#### 📍 Location (California)")

    inputs["Latitude"] = st.sidebar.slider(
        "Latitude (North ↑ South ↓)",
        min_value=32.5, max_value=42.0, value=35.6, step=0.1,
        help="Geographic latitude. Northern California (San Francisco ~37.8) "
             "vs Southern California (Los Angeles ~34.0, San Diego ~32.7).",
    )

    inputs["Longitude"] = st.sidebar.slider(
        "Longitude (West ← East →)",
        min_value=-124.0, max_value=-114.0, value=-119.6, step=0.1,
        help="Geographic longitude. Coastal areas (e.g. SF = -122.4, LA = -118.2) "
             "tend to have higher house prices than inland areas.",
    )

    st.sidebar.markdown("---")
    predict_clicked = st.sidebar.button("🔮 Predict Price", use_container_width=True)

    st.sidebar.markdown("""
    <div style='margin-top: 16px; color: #718096; font-size: 0.78rem; line-height: 1.6;'>
    <b>📌 Tip:</b> Hover over any slider label to see a detailed explanation.<br><br>
    <b>Dataset:</b> California Housing (1990 Census)<br>
    <b>Source:</b> scikit-learn · 20,640 districts
    </div>
    """, unsafe_allow_html=True)

    return inputs, predict_clicked


# ── Tabs ──────────────────────────────────────────────────────────────────────

def render_prediction_tab(model, inputs, predict_clicked):
    st.markdown("### 🔮 House Price Prediction")

    feature_values = [inputs[f] for f in FEATURE_NAMES]

    # Auto-predict on slider change, or on button click
    price = predict_price(model, feature_values)

    st.markdown(f"""
    <div class="price-card">
        <p>Estimated Median House Value</p>
        <h1>${price:,.0f}</h1>
        <p>Based on the selected district characteristics</p>
    </div>
    """, unsafe_allow_html=True)

    # Input summary table
    st.markdown('<div class="section-header">📋 Your Input Summary</div>', unsafe_allow_html=True)
    input_df = pd.DataFrame(
        {"Feature": FEATURE_LABELS.values(), "Value": [inputs[f] for f in FEATURE_NAMES]}
    )
    st.dataframe(input_df, use_container_width=True, hide_index=True)


def render_model_performance_tab(metrics_data):
    st.markdown("### 📊 Model Performance")

    if metrics_data is None:
        st.warning("No metrics file found. Please run `python train.py` first.")
        return

    best_model  = metrics_data["best_model"]
    all_metrics = metrics_data["all_metrics"]

    st.success(f"🏆 Best Model Selected: **{best_model}**")

    # Metrics table
    rows = []
    for name, m in all_metrics.items():
        rows.append({
            "Model":  f"★ {name}" if name == best_model else name,
            "RMSE ↓": m["RMSE"],
            "MAE ↓":  m["MAE"],
            "R² ↑":   m["R2"],
        })
    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.highlight_min(subset=["RMSE ↓", "MAE ↓"], color="#1a3a1a")
                .highlight_max(subset=["R² ↑"],             color="#1a3a1a"),
        use_container_width=True,
        hide_index=True,
    )

    # Bar chart — RMSE comparison
    fig = px.bar(
        df, x="Model", y="RMSE ↓",
        title="RMSE Comparison Across Models (lower is better)",
        color="RMSE ↓",
        color_continuous_scale="Viridis_r",
        template="plotly_dark",
    )
    fig.update_layout(showlegend=False, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117")
    st.plotly_chart(fig, use_container_width=True)

    # Best model key metrics
    best_m = all_metrics[best_model]
    st.markdown('<div class="section-header">🏆 Best Model Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class="metric-card"><h2>{best_m['RMSE']}</h2><p>RMSE</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><h2>{best_m['MAE']}</h2><p>MAE</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><h2>{best_m['R2']}</h2><p>R² Score</p></div>""", unsafe_allow_html=True)


def render_eda_tab(df):
    st.markdown("### 📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    # Target distribution
    with col1:
        fig = px.histogram(
            df, x="MedHouseVal",
            title="Distribution of Median House Values",
            nbins=50,
            color_discrete_sequence=["#667eea"],
            template="plotly_dark",
        )
        fig.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        st.plotly_chart(fig, use_container_width=True)

    # Median Income vs House Value
    with col2:
        fig = px.scatter(
            df.sample(2000, random_state=42),
            x="MedInc", y="MedHouseVal",
            title="Median Income vs House Value",
            color="MedHouseVal",
            color_continuous_scale="Viridis",
            opacity=0.6,
            template="plotly_dark",
        )
        fig.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown('<div class="section-header">🔥 Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    corr = df.corr(numeric_only=True)
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title="Correlation Matrix",
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Geographic map
    st.markdown('<div class="section-header">🗺️ California Median House Values by Location</div>', unsafe_allow_html=True)
    fig = px.scatter_mapbox(
        df.sample(3000, random_state=42),
        lat="Latitude",
        lon="Longitude",
        color="MedHouseVal",
        size="MedHouseVal",
        color_continuous_scale="Viridis",
        size_max=8,
        zoom=5,
        mapbox_style="carto-darkmatter",
        title="House Prices Across California Districts",
        labels={"MedHouseVal": "Median Value ($100K)"},
    )
    fig.update_layout(paper_bgcolor="#0e1117", height=550)
    st.plotly_chart(fig, use_container_width=True)


def render_about_tab():
    st.markdown("### ℹ️ About This Project")

    st.markdown("""
    **California House Price Prediction** is a complete end-to-end machine learning project
    built to demonstrate proficiency in the full ML workflow — from raw data to a deployed
    web application.

    ---

    #### 🎯 Problem Statement
    Predict the **median house value** for California districts based on demographic and
    geographic features from the 1990 US Census.

    #### 📦 Dataset
    | Property       | Value                          |
    |---------------|-------------------------------|
    | Source        | `sklearn.datasets.fetch_california_housing` |
    | Records       | 20,640 districts               |
    | Features      | 8 numerical                    |
    | Target        | Median House Value ($100,000s) |
    | Year          | 1990 US Census                 |

    #### 🛠️ Tech Stack
    """)

    badges = [
        "Python 3.11", "scikit-learn", "XGBoost",
        "Pandas", "NumPy", "Streamlit", "Plotly", "Joblib",
    ]
    badge_html = " ".join(f'<span class="badge">{b}</span>' for b in badges)
    st.markdown(badge_html, unsafe_allow_html=True)

    st.markdown("""
    ---

    #### 🗂️ Project Structure
    ```
    house price prediction/
    ├── src/
    │   ├── data/            # Data loading
    │   ├── features/        # Preprocessing pipeline
    │   ├── models/          # Train, evaluate, predict
    │   └── utils/           # Config & logger
    ├── models/              # Saved .pkl model
    ├── artifacts/           # Metrics JSON
    ├── notebooks/           # EDA notebook
    ├── train.py             # Training script
    ├── app.py               # This Streamlit app
    └── requirements.txt
    ```

    #### 🚀 How to Run Locally
    ```bash
    pip install -r requirements.txt
    python train.py
    streamlit run app.py
    ```
    """)


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
        <h1 style='color:#e2e8f0; font-size:2.5rem; font-weight:800;'>
            🏡 California House Price Predictor
        </h1>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Load resources
    model        = load_model()
    metrics_data = load_metrics()
    df           = load_dataset()

    # Sidebar
    inputs, predict_clicked = render_sidebar()

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Prediction",
        "📊 Model Performance",
        "📈 Data Analysis",
        "ℹ️ About",
    ])

    with tab1:
        render_prediction_tab(model, inputs, predict_clicked)

    with tab2:
        render_model_performance_tab(metrics_data)

    with tab3:
        render_eda_tab(df)

    with tab4:
        render_about_tab()


if __name__ == "__main__":
    main()
