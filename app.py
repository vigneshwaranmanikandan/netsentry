
import os
import streamlit as st
import pandas as pd
import plotly.express as px

from src.detection import (
    load_model,
    detect_anomalies,
    prepare_input,
    discover_patterns
)

from src.evaluation import evaluate_clusters


# -------------------------
# PAGE CONFIGURATION
# -------------------------

st.set_page_config(
    page_title="NetSentry",
    page_icon="🛡️",
    layout="wide"
)


# -------------------------
# CUSTOM DESIGN
# -------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --ns-bg: #0B1220;
    --ns-sidebar: #111C30;
    --ns-card: #17243A;
    --ns-card-hover: #1D2D46;
    --ns-border: #263750;
    --ns-blue: #38BDF8;
    --ns-purple: #818CF8;
    --ns-green: #34D399;
    --ns-red: #F87171;
    --ns-amber: #FBBF24;
    --ns-text: #F8FAFC;
    --ns-muted: #94A3B8;
}

html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: var(--ns-bg);
    color: var(--ns-text);
}

[data-testid="stHeader"] {
    background: rgba(11, 18, 32, 0.92);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111C30 0%, #0E192B 100%);
    border-right: 1px solid var(--ns-border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--ns-text);
    letter-spacing: -0.03em;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--ns-muted);
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.35rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 0.55rem 0.7rem;
    transition: all 0.18s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1B2B43;
    border-color: #2B4564;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(56, 189, 248, 0.13);
    border: 1px solid rgba(56, 189, 248, 0.38);
}

h1, h2, h3 {
    color: var(--ns-text) !important;
    letter-spacing: -0.035em;
}

h1 {
    font-weight: 800 !important;
    font-size: clamp(1.8rem, 3vw, 2.35rem) !important;
}

h2, h3 {
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #D6E0EE;
}

[data-testid="stCaptionContainer"], .stCaption {
    color: var(--ns-muted) !important;
}

hr {
    border-color: var(--ns-border) !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192941 0%, #142238 100%);
    border: 1px solid var(--ns-border);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
    transition: transform 0.18s ease, border-color 0.18s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: #3A587B;
}

[data-testid="stMetricLabel"] p {
    color: var(--ns-muted) !important;
    font-size: 0.82rem;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--ns-text) !important;
    font-weight: 800;
}

[data-testid="stMetricDelta"] {
    font-size: 0.78rem;
}

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #0284C7 0%, #2563EB 100%);
    color: #FFFFFF;
    border: 1px solid rgba(125, 211, 252, 0.35);
    border-radius: 10px;
    padding: 0.55rem 1rem;
    font-weight: 650;
    transition: all 0.18s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #0EA5E9 0%, #3B82F6 100%);
    border-color: #7DD3FC;
    color: #FFFFFF;
    transform: translateY(-1px);
}

.stButton > button:focus, .stDownloadButton > button:focus {
    box-shadow: 0 0 0 0.2rem rgba(56, 189, 248, 0.22);
}

[data-testid="stFileUploader"] section {
    background: #142238;
    border: 1px dashed #3B587A;
    border-radius: 14px;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--ns-blue);
    background: #172B45;
}

[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--ns-border);
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background: #142238;
    border-color: #344B68;
    border-radius: 9px;
    color: var(--ns-text);
}

[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid var(--ns-border);
}

[data-testid="stExpander"] {
    background: #142238;
    border: 1px solid var(--ns-border);
    border-radius: 12px;
}

.stProgress > div > div > div > div {
    background: var(--ns-blue);
}

a {
    color: var(--ns-blue) !important;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# Consistent Plotly styling across all visualizations.
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = [
    "#38BDF8", "#818CF8", "#34D399", "#FBBF24", "#F87171", "#A78BFA"
]

def style_chart(fig):
    """Apply NetSentry's shared visual style to Plotly figures."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#D6E0EE", size=12),
        title=dict(font=dict(color="#F8FAFC", size=17), x=0.02, xanchor="left"),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="#263750",
            font=dict(color="#CBD5E1")
        ),
        margin=dict(l=18, r=18, t=58, b=18),
        colorway=["#38BDF8", "#818CF8", "#34D399", "#FBBF24", "#F87171", "#A78BFA"]
    )
    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.13)",
        zerolinecolor="rgba(148,163,184,0.18)",
        linecolor="#34465F",
        tickfont=dict(color="#AFC0D4"),
        title_font=dict(color="#CBD5E1")
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.13)",
        zerolinecolor="rgba(148,163,184,0.18)",
        linecolor="#34465F",
        tickfont=dict(color="#AFC0D4"),
        title_font=dict(color="#CBD5E1")
    )
    return fig


# -------------------------
# MODEL LOADING
# -------------------------

MODEL_PATH = "models/netsentry_model.pkl"

st.sidebar.title("🛡️ NetSentry")

st.sidebar.caption(
    "NETWORK BEHAVIOR INTELLIGENCE"
)
st.sidebar.markdown(
    "<div style='height:1px;background:#263750;margin:18px 0 14px 0;'></div>",
    unsafe_allow_html=True
)

if not os.path.exists(MODEL_PATH):

    st.error(
        "Trained model not found. "
        "Run python src/train_model.py first."
    )

    st.stop()

artifact = load_model()


# -------------------------
# SESSION STATE
# -------------------------

if "results" not in st.session_state:
    st.session_state.results = None

if "original_data" not in st.session_state:
    st.session_state.original_data = None

if "processed_data" not in st.session_state:
    st.session_state.processed_data = None


# -------------------------
# NAVIGATION
# -------------------------

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Upload Traffic",
        "Anomaly Detection",
        "Pattern Discovery",
        "Single Flow Analyzer",
        "Model Evaluation",
        "Reports"
    ]
)


# =========================
# DASHBOARD
# =========================

if page == "Dashboard":

    st.title("🛡️ NetSentry Security Dashboard")

    st.caption(
        "Unsupervised Network Behavior Intelligence System"
    )

    results = st.session_state.results

    if results is None:

        st.info(
            "Upload network traffic to begin analysis."
        )

    else:

        total = len(results)

        anomalies = (
            results["Status"] == "Anomaly"
        ).sum()

        normal = total - anomalies

        anomaly_rate = (
            anomalies / total * 100
            if total else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Traffic Records",
            f"{total:,}"
        )

        c2.metric(
            "Normal Records",
            f"{normal:,}"
        )

        c3.metric(
            "Anomalies",
            f"{anomalies:,}"
        )

        c4.metric(
            "Anomaly Rate",
            f"{anomaly_rate:.2f}%"
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            counts = (
                results["Status"]
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Count")
            )

            fig = px.pie(
                counts,
                names="Status",
                values="Count",
                hole=0.5,
                title="Traffic Distribution",
                color="Status",
                color_discrete_map={
                    "Normal": "#34D399",
                    "Anomaly": "#F87171"
                }
            )

            style_chart(fig)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.histogram(
                results,
                x="Anomaly Score",
                color="Status",
                nbins=40,
                title="Anomaly Score Distribution",
                color_discrete_map={
                    "Normal": "#34D399",
                    "Anomaly": "#F87171"
                }
            )

            style_chart(fig)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Top Suspicious Records")

        suspicious = (
            results[
                results["Status"] == "Anomaly"
            ]
            .sort_values(
                "Anomaly Score",
                ascending=False
            )
            .head(10)
        )

        st.dataframe(
            suspicious,
            use_container_width=True
        )


# =========================
# UPLOAD TRAFFIC
# =========================

elif page == "Upload Traffic":

    st.title("📂 Upload Network Traffic")

    st.write(
        "Upload your network traffic CSV file for analysis."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file:

        try:

            df = pd.read_csv(uploaded_file)

            df.columns = (
                df.columns
                .str.strip()
                .str.lower()
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            st.write(
                "Dataset shape:",
                df.shape
            )

            if st.button(
                "Analyze Network Traffic",
                type="primary"
            ):

                with st.spinner(
                    "Analyzing network behavior..."
                ):

                    results, processed = detect_anomalies(
                        df,
                        artifact
                    )

                    st.session_state.results = results

                    st.session_state.original_data = df

                    st.session_state.processed_data = processed

                    st.session_state.discovery = None

                st.success(
                    "Network analysis completed!"
                )

                st.info(
                    "Open the Dashboard to inspect results."
                )

        except Exception as e:

            st.error(
                f"Unable to process dataset: {e}"
            )


# =========================
# ANOMALY DETECTION
# =========================

elif page == "Anomaly Detection":

    st.title("🚨 Anomaly Investigation")

    results = st.session_state.results

    if results is None:

        st.warning(
            "Upload network traffic first."
        )

    else:

        option = st.selectbox(
            "Filter records",
            ["All", "Normal", "Anomaly"]
        )

        if option == "All":
            filtered = results

        else:
            filtered = results[
                results["Status"] == option
            ]

        st.dataframe(
            filtered.sort_values(
                "Anomaly Score",
                ascending=False
            ),
            use_container_width=True
        )

        suspicious = results[
            results["Status"] == "Anomaly"
        ].sort_values(
            "Anomaly Score",
            ascending=False
        )

        if not suspicious.empty:

            st.subheader("Investigate a Record")

            selected = st.selectbox(
                "Select suspicious record",
                suspicious.index.tolist()
            )

            st.write(
                "Anomaly score:",
                results.loc[selected, "Anomaly Score"]
            )

            original = st.session_state.original_data

            st.json(
                original.loc[selected].to_dict()
            )


# =========================
# PATTERN DISCOVERY
# =========================

elif page == "Pattern Discovery":

    st.title("🔍 Network Behavior Discovery")

    processed = st.session_state.processed_data

    if processed is None:

        st.warning(
            "Upload network traffic first."
        )

    else:

        cluster_count = st.slider(
            "Number of K-Means clusters",
            2,
            8,
            4
        )

        if st.button(
            "Discover Network Patterns"
        ):

            with st.spinner(
                "Discovering traffic patterns..."
            ):

                discovery = discover_patterns(
                    processed,
                    n_clusters=cluster_count
                )

                st.session_state.discovery = discovery

        discovery = st.session_state.discovery

        if discovery is not None:

            plot_df = pd.DataFrame({
                "Component 1":
                    discovery["coordinates"][:, 0],

                "Component 2":
                    discovery["coordinates"][:, 1],

                "K-Means Cluster":
                    discovery["kmeans_labels"].astype(str),

                "DBSCAN Cluster":
                    discovery["dbscan_labels"].astype(str)
            })

            left, right = st.columns(2)

            with left:

                fig = px.scatter(
                    plot_df,
                    x="Component 1",
                    y="Component 2",
                    color="K-Means Cluster",
                    title="K-Means Clustering"
                )

                style_chart(fig)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                fig = px.scatter(
                    plot_df,
                    x="Component 1",
                    y="Component 2",
                    color="DBSCAN Cluster",
                    title="DBSCAN Clustering"
                )

                style_chart(fig)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Clustering Evaluation")

            kmeans_metrics = evaluate_clusters(
                discovery["coordinates"],
                discovery["kmeans_labels"]
            )

            dbscan_metrics = evaluate_clusters(
                discovery["coordinates"],
                discovery["dbscan_labels"]
            )

            c1, c2 = st.columns(2)

            with c1:
                st.write("K-Means")
                st.write(kmeans_metrics)

            with c2:
                st.write("DBSCAN")
                st.write(dbscan_metrics)


# =========================
# SINGLE FLOW ANALYZER
# =========================

elif page == "Single Flow Analyzer":

    st.title("🔎 Single Network Flow Analyzer")

    st.write(
        "Upload a CSV containing exactly one network flow. "
        "It must contain all 42 model input features."
    )

    single_file = st.file_uploader(
        "Upload one-flow CSV",
        type=["csv"],
        key="single_flow"
    )

    if single_file:

        try:

            flow = pd.read_csv(single_file)

            if len(flow) != 1:
                st.error(
                    "Please upload exactly one record."
                )

            elif st.button(
                "Analyze Single Flow",
                type="primary"
            ):

                result, _ = detect_anomalies(
                    flow,
                    artifact
                )

                if result["Status"].iloc[0] == "Anomaly":

                    st.error(
                        "Unusual network behavior detected. "
                        "Further investigation is recommended."
                    )

                else:

                    st.success(
                        "No anomaly detected by the model."
                    )

                st.metric(
                    "Anomaly Score",
                    f"{result['Anomaly Score'].iloc[0]:.5f}"
                )

        except Exception as e:

            st.error(str(e))


# =========================
# MODEL EVALUATION
# =========================

elif page == "Model Evaluation":

    st.title("📊 Model Evaluation")

    original = st.session_state.original_data

    results = st.session_state.results

    if original is None or results is None:

        st.warning(
            "Upload and analyze the testing CSV first."
        )

    elif "label" not in original.columns:

        st.warning(
            "Ground-truth labels are not available."
        )

    else:

        from sklearn.metrics import (
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
            confusion_matrix
        )

        y_true = original["label"].astype(int)

        y_pred = (
            results["Status"]
            .map({
                "Normal": 0,
                "Anomaly": 1
            })
        )

        y_score = results["Anomaly Score"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Precision",
            f"{precision_score(y_true, y_pred):.3f}"
        )

        c2.metric(
            "Recall",
            f"{recall_score(y_true, y_pred):.3f}"
        )

        c3.metric(
            "F1 Score",
            f"{f1_score(y_true, y_pred):.3f}"
        )

        c4.metric(
            "ROC-AUC",
            f"{roc_auc_score(y_true, y_score):.3f}"
        )

        matrix = confusion_matrix(
            y_true,
            y_pred
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Normal", "Attack"],
            y=["Normal", "Attack"],
            title="Confusion Matrix"
        )

        style_chart(fig)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Ground-truth labels are used only for evaluation, "
            "not model training."
        )


# =========================
# REPORTS
# =========================

elif page == "Reports":

    st.title("📑 Investigation Reports")

    results = st.session_state.results

    if results is None:

        st.warning(
            "No analysis results available."
        )

    else:

        report = results.copy()

        # Include original columns for investigation
        original = st.session_state.original_data

        report = pd.concat(
            [
                original.reset_index(drop=True),
                report.reset_index(drop=True)
            ],
            axis=1
        )

        st.write(
            "Total analyzed records:",
            len(report)
        )

        st.download_button(
            "Download Complete Report",
            data=report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="netsentry_report.csv",
            mime="text/csv"
        )

        suspicious = report[
            report["Status"] == "Anomaly"
        ]

        st.download_button(
            "Download Suspicious Records",
            data=suspicious.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="suspicious_traffic.csv",
            mime="text/csv"
        )
