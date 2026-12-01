
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# ============================================================
# CHAINLENS 3.1 — PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ChainLens | Blockchain Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0B1020;
    --sidebar: #10182B;
    --card: #151F35;
    --input: #192641;
    --border: #344563;
    --purple: #8B5CF6;
    --purple-light: #A78BFA;
    --text: #F8FAFC;
    --muted: #B6C3D6;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

/* Compact top spacing */
[data-testid="stMainBlockContainer"] {
    padding-top: 0.85rem !important;
    padding-bottom: 1.2rem !important;
    max-width: 1500px !important;
}

[data-testid="stHeader"] {
    background: var(--bg) !important;
    height: 2.5rem !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--sidebar) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem !important;
}

[data-testid="stSidebar"] * {
    color: #DCE5F2;
}

.brand {
    color: #A78BFA !important;
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -1px;
}

.brand-sub {
    color: #94A3B8 !important;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 3px;
}

.section-label {
    color: #B9A3FF !important;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin: 5px 0 9px 0;
}

/* Headings and normal text */
h1, h2, h3, h4 {
    color: #F8FAFC !important;
    font-family: 'Inter', sans-serif !important;
}

h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 1.4rem !important;
    font-weight: 700 !important;
}

h3 {
    font-size: 1.05rem !important;
    font-weight: 700 !important;
}

[data-testid="stMarkdownContainer"] p,
.stMarkdown p {
    color: #CBD5E1;
}

/* Custom notice boxes */
.cl-notice {
    display: block !important;
    width: 100% !important;
    box-sizing: border-box !important;
    padding: 15px 18px !important;
    margin: 8px 0 16px 0 !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
    font-weight: 500 !important;
    color: #F8FAFC !important;
    opacity: 1 !important;
    visibility: visible !important;
}

.cl-notice * {
    color: #F8FAFC !important;
    opacity: 1 !important;
    visibility: visible !important;
}

.cl-notice-info {
    background: #172943 !important;
    border: 1px solid #5277A8 !important;
    border-left: 4px solid #60A5FA !important;
}

.cl-notice-warning {
    background: #302719 !important;
    border: 1px solid #8A682D !important;
    border-left: 4px solid #FBBF24 !important;
}

.cl-notice-success {
    background: #142D29 !important;
    border: 1px solid #367D68 !important;
    border-left: 4px solid #34D399 !important;
}

.cl-notice-error {
    background: #351D28 !important;
    border: 1px solid #87445A !important;
    border-left: 4px solid #FB7185 !important;
}

.cl-notice-title {
    display: block !important;
    color: #FFFFFF !important;
    font-size: 14px !important;
    font-weight: 800 !important;
    margin-bottom: 3px !important;
}

.cl-notice-body {
    display: block !important;
    color: #E8EEF8 !important;
    font-size: 13px !important;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #182640, #121C30) !important;
    border: 1px solid #344563 !important;
    border-radius: 12px !important;
    padding: 16px 18px !important;
    min-height: 108px !important;
}

.metric-label {
    color: #B6C3D6 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

.metric-value {
    color: #FFFFFF !important;
    font-size: 25px !important;
    font-weight: 800 !important;
    margin-top: 8px !important;
}

.metric-caption {
    color: #B9A3FF !important;
    font-size: 10px !important;
    margin-top: 4px !important;
}

/* Feature cards */
.content-card {
    background: #151F35 !important;
    border: 1px solid #344563 !important;
    border-radius: 12px !important;
    padding: 18px !important;
    min-height: 145px !important;
}

.content-card h3 {
    color: #FFFFFF !important;
    margin-top: 0 !important;
}

.content-card p {
    color: #CBD5E1 !important;
    font-size: 13px !important;
    line-height: 1.65 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #151F35 !important;
    border: 1px solid #344563 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #192641 !important;
    border: 1px dashed #7185A5 !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] span {
    color: #F1F5F9 !important;
    opacity: 1 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #293956 !important;
    color: #FFFFFF !important;
    border: 1px solid #7185A5 !important;
    border-radius: 8px !important;
}

/* Inputs and selects */
.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background: #192641 !important;
    color: #FFFFFF !important;
    border-color: #475979 !important;
}

label, [data-testid="stWidgetLabel"] p {
    color: #E2E8F0 !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: #7C3AED !important;
    color: #FFFFFF !important;
    border: 1px solid #8B5CF6 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #6D28D9 !important;
    border-color: #A78BFA !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #151F35 !important;
    border: 1px solid #344563 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #F8FAFC !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #344563 !important;
    border-radius: 10px !important;
}

/* Dividers and footer */
hr {
    border-color: #293650 !important;
}

.footer {
    text-align: center;
    color: #94A3B8 !important;
    font-size: 10px;
    padding: 18px;
    letter-spacing: 1px;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# REUSABLE UI HELPERS
# ============================================================

def notice(title, message, kind="info"):
    """Render a high-contrast notice with controlled colours."""
    allowed = {"info", "warning", "success", "error"}
    kind = kind if kind in allowed else "info"

    st.markdown(
        f"""
        <div class="cl-notice cl-notice-{kind}">
            <span class="cl-notice-title">{title}</span>
            <span class="cl-notice-body">{message}</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, caption):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def detect_column(columns, keywords):
    for keyword in keywords:
        for col in columns:
            if keyword in str(col).lower():
                return col
    return None


# ============================================================
# DATA PROCESSING
# ============================================================

def build_wallet_features(df, sender_col, receiver_col, amount_col, date_col=None):
    data = df.copy()

    data[amount_col] = pd.to_numeric(data[amount_col], errors="coerce")
    data = data.dropna(subset=[sender_col, receiver_col, amount_col])

    data[sender_col] = data[sender_col].astype(str)
    data[receiver_col] = data[receiver_col].astype(str)

    wallets = sorted(set(data[sender_col]) | set(data[receiver_col]))
    rows = []

    for wallet in wallets:
        outgoing = data[data[sender_col] == wallet]
        incoming = data[data[receiver_col] == wallet]

        counterparties = (
            set(outgoing[receiver_col].unique())
            | set(incoming[sender_col].unique())
        )

        values = pd.concat(
            [outgoing[amount_col], incoming[amount_col]],
            ignore_index=True
        )

        active_days = 0
        if date_col and date_col in data.columns:
            dates = pd.to_datetime(
                pd.concat(
                    [outgoing[date_col], incoming[date_col]],
                    ignore_index=True
                ),
                errors="coerce"
            ).dropna()
            active_days = dates.dt.date.nunique()

        sent = float(outgoing[amount_col].sum())
        received = float(incoming[amount_col].sum())

        rows.append({
            "Wallet": wallet,
            "Transaction_Frequency": len(outgoing) + len(incoming),
            "Total_Sent": sent,
            "Total_Received": received,
            "Total_Value": sent + received,
            "Average_Transaction_Value": float(values.mean()) if len(values) else 0.0,
            "Counterparty_Diversity": len(counterparties),
            "Active_Days": active_days
        })

    result = pd.DataFrame(rows)
    return result.replace([np.inf, -np.inf], np.nan).fillna(0)


def calculate_risk(data):
    result = data.copy()
    score = np.zeros(len(result), dtype=float)

    weighted_features = [
        ("Transaction_Frequency", 1 / 3),
        ("Total_Value", 1 / 3),
        ("Counterparty_Diversity", 1 / 3)
    ]

    for feature, weight in weighted_features:
        values = np.log1p(result[feature].clip(lower=0))
        score += values.rank(pct=True).fillna(0).to_numpy() * 100 * weight

    result["Risk_Score"] = np.round(score, 2)

    result["Risk_Category"] = pd.cut(
        result["Risk_Score"],
        bins=[-0.001, 40, 70, 100.001],
        labels=["Low", "Medium", "High"],
        include_lowest=True
    ).astype(str)

    return result


def run_clustering(data, k):
    candidate_features = [
        "Transaction_Frequency",
        "Total_Value",
        "Average_Transaction_Value",
        "Counterparty_Diversity",
        "Active_Days"
    ]

    features = [
        col for col in candidate_features
        if col in data.columns and data[col].nunique() > 1
    ]

    if len(features) < 2:
        raise ValueError(
            "At least two varying numeric wallet features are required for clustering."
        )

    X = data[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled)

    output = data.copy()
    output["Cluster"] = labels

    score = None

    if len(output) > k and len(np.unique(labels)) > 1:
        score = float(silhouette_score(scaled, labels))

    return output, scaled, features, score


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "wallet_data": None,
    "model_data": None,
    "scaled_data": None,
    "model_features": None,
    "silhouette": None,
    "raw_data": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">◈ ChainLens</div>
        <div class="brand-sub">BLOCKCHAIN INTELLIGENCE</div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Wallet Explorer",
            "Transaction Analytics",
            "Clustering Analysis",
            "Model Evaluation",
            "Compliance Review"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-label">MODEL CONFIGURATION</div>',
        unsafe_allow_html=True
    )

    st.write("**Algorithm:** K-Means")
    st.write("**Learning:** Unsupervised")
    st.write("**Scaling:** StandardScaler")

    clusters = st.slider(
        "Number of clusters (K)",
        min_value=2,
        max_value=10,
        value=3
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-label">DATASET STATUS</div>',
        unsafe_allow_html=True
    )

    if st.session_state.model_data is not None:
        notice(
            "Dataset ready",
            "Wallet features and clusters are available.",
            "success"
        )
    else:
        notice(
            "Awaiting dataset",
            "Upload a transaction CSV to begin analysis.",
            "info"
        )

    st.markdown("---")
    st.caption("CHAINLENS v3.1")
    st.caption("Blockchain Behaviour Intelligence")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="section-label">INTELLIGENCE PLATFORM / DASHBOARD</div>',
    unsafe_allow_html=True
)

st.markdown("# Blockchain Intelligence")

st.markdown(
    "Discover wallet behaviour. Identify patterns. Prioritize compliance reviews."
)

st.divider()


# ============================================================
# CSV UPLOAD AND COLUMN MAPPING
# ============================================================

st.markdown("### Data Management")

st.markdown(
    '<div class="section-label">IMPORT BLOCKCHAIN TRANSACTIONS</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload your blockchain transaction CSV",
    type=["csv"],
    help="Upload a CSV containing sender, receiver and transaction amount fields."
)

if uploaded_file is not None:

    try:
        raw_df = pd.read_csv(uploaded_file)

        if raw_df.empty:

            notice(
                "Empty dataset",
                "The uploaded CSV contains no records.",
                "error"
            )

        else:

            notice(
                "Dataset loaded",
                f"Successfully loaded {len(raw_df):,} transaction records. Configure the columns below.",
                "success"
            )

            columns = list(raw_df.columns)

            sender_guess = detect_column(
                columns,
                ["from_address", "sender", "from", "source"]
            )

            receiver_guess = detect_column(
                columns,
                ["to_address", "receiver", "to", "destination"]
            )

            amount_guess = detect_column(
                columns,
                ["amount", "value", "transaction_value", "quantity"]
            )

            date_guess = detect_column(
                columns,
                ["timestamp", "datetime", "date", "time"]
            )

            with st.expander(
                "Dataset column configuration",
                expanded=True
            ):

                col1, col2 = st.columns(2)

                with col1:

                    sender_col = st.selectbox(
                        "Sender wallet column",
                        columns,
                        index=columns.index(sender_guess) if sender_guess else 0
                    )

                    amount_col = st.selectbox(
                        "Transaction amount column",
                        columns,
                        index=columns.index(amount_guess) if amount_guess else 0
                    )

                with col2:

                    receiver_default_index = (
                        columns.index(receiver_guess)
                        if receiver_guess
                        else min(1, len(columns) - 1)
                    )

                    receiver_col = st.selectbox(
                        "Receiver wallet column",
                        columns,
                        index=receiver_default_index
                    )

                    date_options = ["None"] + columns

                    date_default_index = (
                        date_options.index(date_guess)
                        if date_guess else 0
                    )

                    date_col = st.selectbox(
                        "Transaction date column (optional)",
                        date_options,
                        index=date_default_index
                    )

                run_button = st.button(
                    "Process Dataset & Run ML",
                    use_container_width=True
                )

            if run_button:

                if sender_col == receiver_col:

                    notice(
                        "Column selection error",
                        "Sender and receiver columns must be different.",
                        "error"
                    )

                elif amount_col in [sender_col, receiver_col]:

                    notice(
                        "Column selection error",
                        "Choose a separate numerical transaction amount column.",
                        "error"
                    )

                else:

                    try:

                        with st.spinner(
                            "Engineering wallet features and training K-Means..."
                        ):

                            actual_date_col = (
                                None if date_col == "None" else date_col
                            )

                            wallet_features = build_wallet_features(
                                raw_df,
                                sender_col,
                                receiver_col,
                                amount_col,
                                actual_date_col
                            )

                            if wallet_features.empty:
                                raise ValueError(
                                    "No valid wallet records were found in the selected columns."
                                )

                            if len(wallet_features) < clusters:
                                raise ValueError(
                                    f"Only {len(wallet_features)} wallets were found. Reduce K to {len(wallet_features)} or fewer."
                                )

                            wallet_features = calculate_risk(
                                wallet_features
                            )

                            clustered, scaled, features, score = run_clustering(
                                wallet_features,
                                clusters
                            )

                            st.session_state.wallet_data = wallet_features
                            st.session_state.model_data = clustered
                            st.session_state.scaled_data = scaled
                            st.session_state.model_features = features
                            st.session_state.silhouette = score
                            st.session_state.raw_data = raw_df

                        notice(
                            "Machine learning completed",
                            f"Processed {len(clustered):,} wallets into {clusters} K-Means clusters.",
                            "success"
                        )

                        st.rerun()

                    except Exception as exc:

                        notice(
                            "Processing error",
                            str(exc),
                            "error"
                        )

            with st.expander("Raw dataset preview"):
                st.dataframe(
                    raw_df.head(10),
                    use_container_width=True
                )

    except Exception as exc:

        notice(
            "CSV reading error",
            str(exc),
            "error"
        )


# ============================================================
# DATASET CHECK
# ============================================================

model_data = st.session_state.model_data
wallet_data = st.session_state.wallet_data

if model_data is None or wallet_data is None:

    st.markdown("## Platform Overview")

    notice(
        "Platform Overview",
        "Upload a blockchain transaction dataset and process it to activate the analytics and machine learning modules.",
        "info"
    )

    st.markdown("### Intelligence Modules")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="content-card">
            <h3>01 · Wallet Behaviour</h3>
            <p>
                Analyze transaction frequency, wallet activity,
                transaction value and counterparty diversity.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="content-card">
            <h3>02 · K-Means Engine</h3>
            <p>
                Discover wallet behaviour patterns through
                unsupervised machine learning.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="content-card">
            <h3>03 · Compliance Review</h3>
            <p>
                Prioritize unusual wallet behaviour for
                independent human investigation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    notice(
        "Compliance Notice",
        "Behavioural clustering does not establish criminal activity. All review priorities require independent investigation.",
        "warning"
    )

    st.markdown("""
    <div class="footer">
        CHAINLENS © 2026 · BLOCKCHAIN WALLET BEHAVIOUR INTELLIGENCE
        <br><br>
        MACHINE LEARNING RESEARCH PROJECT · K-MEANS CLUSTERING
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# ============================================================
# SHARED METRICS
# ============================================================

total_wallets = len(model_data)

total_transactions = int(
    model_data["Transaction_Frequency"].sum() / 2
)

total_volume = model_data["Total_Value"].sum() / 2

high_risk = int(
    (model_data["Risk_Category"] == "High").sum()
)

medium_risk = int(
    (model_data["Risk_Category"] == "Medium").sum()
)

low_risk = int(
    (model_data["Risk_Category"] == "Low").sum()
)


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown("## Platform Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Wallets",
            f"{total_wallets:,}",
            "Unique wallet addresses"
        )

    with c2:
        metric_card(
            "Transactions",
            f"{total_transactions:,}",
            "Estimated transfer count"
        )

    with c3:
        metric_card(
            "Transaction Volume",
            f"{total_volume:,.2f}",
            "Combined transfer value"
        )

    with c4:
        metric_card(
            "High Priority",
            f"{high_risk:,}",
            "Wallets flagged for review"
        )

    st.markdown("### Behavioural Intelligence")

    col1, col2 = st.columns(2)

    with col1:

        counts = (
            model_data["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Wallets")
        )

        fig = px.bar(
            counts,
            x="Cluster",
            y="Wallets",
            color="Cluster",
            title="Wallet Distribution Across Clusters",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#151F35",
            plot_bgcolor="#151F35"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        risk_counts = (
            model_data["Risk_Category"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Category",
            "Wallets"
        ]

        fig = px.pie(
            risk_counts,
            names="Risk Category",
            values="Wallets",
            hole=0.62,
            title="Behavioural Risk Distribution",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#151F35"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("### Wallet Intelligence Preview")

    st.dataframe(
        model_data.sort_values(
            "Risk_Score",
            ascending=False
        ).head(10),
        use_container_width=True
    )


# ============================================================
# WALLET EXPLORER
# ============================================================

elif page == "Wallet Explorer":

    st.markdown("## Wallet Explorer")

    search = st.text_input(
        "Search wallet address",
        placeholder="Enter wallet address..."
    )

    if search:

        selected = model_data[
            model_data["Wallet"].str.contains(
                search,
                case=False,
                regex=False
            )
        ]

        if selected.empty:

            notice(
                "No wallet found",
                "Try another wallet address or search term.",
                "info"
            )

        else:

            st.dataframe(
                selected,
                use_container_width=True
            )

            wallet = selected.iloc[0]

            c1, c2, c3 = st.columns(3)

            with c1:
                metric_card(
                    "Transaction Frequency",
                    f"{wallet['Transaction_Frequency']:.0f}",
                    "Wallet activity"
                )

            with c2:
                metric_card(
                    "Total Value",
                    f"{wallet['Total_Value']:,.2f}",
                    "Combined sent and received"
                )

            with c3:
                metric_card(
                    "Behavioural Score",
                    f"{wallet['Risk_Score']:.1f}",
                    str(wallet["Risk_Category"])
                )

    else:

        st.dataframe(
            model_data.sort_values(
                "Transaction_Frequency",
                ascending=False
            ),
            use_container_width=True
        )


# ============================================================
# TRANSACTION ANALYTICS
# ============================================================

elif page == "Transaction Analytics":

    st.markdown("## Transaction Analytics")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            model_data,
            x="Transaction_Frequency",
            nbins=30,
            title="Transaction Frequency Distribution",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#151F35",
            plot_bgcolor="#151F35"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.scatter(
            model_data,
            x="Total_Value",
            y="Counterparty_Diversity",
            color="Cluster",
            hover_data=["Wallet", "Risk_Score"],
            title="Transaction Value vs Counterparty Diversity",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#151F35",
            plot_bgcolor="#151F35"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("### Behavioural Statistics")

    st.dataframe(
        model_data[
            [
                "Transaction_Frequency",
                "Total_Value",
                "Average_Transaction_Value",
                "Counterparty_Diversity",
                "Active_Days"
            ]
        ].describe(),
        use_container_width=True
    )


# ============================================================
# CLUSTERING ANALYSIS
# ============================================================

elif page == "Clustering Analysis":

    st.markdown("## Clustering Analysis")

    st.markdown(
        "Explore wallet groups discovered by K-Means."
    )

    scaled = st.session_state.scaled_data

    pca = PCA(n_components=2)

    reduced = pca.fit_transform(scaled)

    plot_data = pd.DataFrame({
        "PC1": reduced[:, 0],
        "PC2": reduced[:, 1],
        "Cluster": model_data["Cluster"].astype(str),
        "Wallet": model_data["Wallet"],
        "Risk Score": model_data["Risk_Score"]
    })

    fig = px.scatter(
        plot_data,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_data=["Wallet", "Risk Score"],
        title="K-Means Wallet Behaviour Clusters",
        template="plotly_dark"
    )

    fig.update_traces(
        marker=dict(size=9)
    )

    fig.update_layout(
        paper_bgcolor="#151F35",
        plot_bgcolor="#151F35",
        height=520
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### Cluster Profiles")

    profile = (
        model_data
        .groupby("Cluster")
        .agg({
            "Transaction_Frequency": "mean",
            "Total_Value": "mean",
            "Counterparty_Diversity": "mean",
            "Average_Transaction_Value": "mean",
            "Risk_Score": "mean",
            "Wallet": "count"
        })
        .round(2)
        .rename(columns={"Wallet": "Wallet_Count"})
    )

    st.dataframe(
        profile,
        use_container_width=True
    )

    st.caption(
        "PCA is used to project the standardized feature space into two dimensions for visualization. "
        "K-Means is trained on the standardized original features."
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":

    st.markdown("## Model Evaluation")

    silhouette = st.session_state.silhouette

    c1, c2, c3 = st.columns(3)

    with c1:

        metric_card(
            "Algorithm",
            "K-Means",
            "Unsupervised learning"
        )

    with c2:

        metric_card(
            "Clusters",
            str(model_data["Cluster"].nunique()),
            "Selected K value"
        )

    with c3:

        metric_card(
            "Silhouette Score",
            f"{silhouette:.3f}" if silhouette is not None else "N/A",
            "Cluster separation and cohesion"
        )

    st.markdown("### Cluster Size Distribution")

    sizes = (
        model_data["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Wallet Count")
    )

    fig = px.bar(
        sizes,
        x="Cluster",
        y="Wallet Count",
        color="Cluster",
        title="Number of Wallets Per Cluster",
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#151F35",
        plot_bgcolor="#151F35"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### Cluster Feature Profiles")

    profile = (
        model_data
        .groupby("Cluster")[st.session_state.model_features]
        .mean()
    )

    st.dataframe(
        profile.round(3),
        use_container_width=True
    )

    notice(
        "Evaluation guidance",
        "The silhouette score measures cluster cohesion and separation. It is not a fraud-detection accuracy score or proof that clusters represent illegal behaviour.",
        "info"
    )


# ============================================================
# COMPLIANCE REVIEW
# ============================================================

elif page == "Compliance Review":

    st.markdown("## Compliance Review Center")

    st.markdown(
        "Prioritize unusual wallet behaviour for further investigation."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        metric_card(
            "High Priority",
            str(high_risk),
            "Highest heuristic scores"
        )

    with c2:

        metric_card(
            "Medium Priority",
            str(medium_risk),
            "Moderate heuristic scores"
        )

    with c3:

        metric_card(
            "Low Priority",
            str(low_risk),
            "Lower heuristic scores"
        )

    st.markdown("### Review Prioritization")

    selected_risk = st.selectbox(
        "Filter by behavioural category",
        ["All", "High", "Medium", "Low"]
    )

    priority = model_data.sort_values(
        "Risk_Score",
        ascending=False
    )

    if selected_risk != "All":

        priority = priority[
            priority["Risk_Category"] == selected_risk
        ]

    st.dataframe(
        priority[
            [
                "Wallet",
                "Transaction_Frequency",
                "Total_Value",
                "Counterparty_Diversity",
                "Risk_Score",
                "Risk_Category",
                "Cluster"
            ]
        ],
        use_container_width=True
    )

    notice(
        "Compliance Notice",
        "Behavioural risk scores are analytical prioritization signals, not proof of illegal activity. Every review requires independent human investigation and supporting evidence.",
        "warning"
    )


# ============================================================
# EXPORT
# ============================================================

st.divider()

st.markdown("### Export Intelligence Results")

export_data = model_data.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Wallet Intelligence Report",
    data=export_data,
    file_name="chainlens_wallet_analysis.csv",
    mime="text/csv",
    use_container_width=True
)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    CHAINLENS © 2026 · BLOCKCHAIN WALLET BEHAVIOUR INTELLIGENCE
    <br><br>
    MACHINE LEARNING RESEARCH PROJECT · K-MEANS CLUSTERING
</div>
""", unsafe_allow_html=True)
