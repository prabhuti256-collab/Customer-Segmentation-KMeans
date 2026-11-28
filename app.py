
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

# ---------------- LOAD FILES ----------------
@st.cache_resource
def load_models():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

@st.cache_data
def load_data():
    segments = pd.read_csv("customer_segments.csv")
    summary = pd.read_csv("cluster_summary.csv")
    with open("model_info.json", "r") as file:
        info = json.load(file)
    return segments, summary, info

try:
    model, scaler = load_models()
    segments, summary, info = load_data()
except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.info("Run py -3.12 train_model.py first.")
    st.stop()

# ---------------- HEADER ----------------
st.title("🛍️ Customer Segmentation Dashboard")
st.write(
    "Group retail customers based on their purchasing behaviour "
    "using the K-Means Clustering algorithm."
)

st.caption("Algorithm: K-Means | Method: RFM Analysis")

st.divider()

# ---------------- KEY METRICS ----------------
st.subheader("📊 Model Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    f"{info['total_customers']:,}"
)

col2.metric(
    "Number of Clusters",
    info["optimal_clusters"]
)

col3.metric(
    "Silhouette Score",
    f"{info['silhouette_score']:.3f}"
)

st.divider()

# ---------------- CUSTOMER PREDICTION ----------------
st.subheader("🔍 Predict Customer Segment")

st.write(
    "Enter a customer's purchase history to predict their cluster."
)

with st.form("customer_prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Days Since Last Purchase",
            min_value=0,
            value=30
        )

    with col2:
        frequency = st.number_input(
            "Number of Purchases",
            min_value=1,
            value=5
        )

    with col3:
        monetary = st.number_input(
            "Total Spending",
            min_value=0.01,
            value=1000.0,
            step=100.0
        )

    predict_button = st.form_submit_button(
        "Predict Customer Cluster",
        type="primary"
    )

if predict_button:
    input_data = pd.DataFrame(
        [[
            np.log1p(recency),
            np.log1p(frequency),
            np.log1p(monetary)
        ]],
        columns=["Recency", "Frequency", "Monetary"]
    )

    scaled_input = scaler.transform(input_data)
    predicted_cluster = model.predict(scaled_input)[0]

    st.success(
        f"Customer belongs to Cluster {predicted_cluster}"
    )

    st.info(
        "Compare this cluster with the cluster summary below "
        "to understand the customer's purchasing behaviour."
    )

st.divider()

# ---------------- CLUSTER SUMMARY ----------------
st.subheader("👥 Customer Cluster Summary")

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Recency, Frequency and Monetary values are average "
    "customer values within each cluster."
)

# ---------------- VISUALIZATIONS ----------------
st.subheader("📈 Data Visualizations")

tab1, tab2, tab3 = st.tabs([
    "Customer Clusters",
    "Elbow Method",
    "Silhouette Analysis"
])

with tab1:
    if os.path.exists("customer_clusters.png"):
        st.image(
            "customer_clusters.png",
            caption="Customer Segmentation by Purchase Behaviour",
            use_container_width=True
        )

with tab2:
    if os.path.exists("elbow_method.png"):
        st.image(
            "elbow_method.png",
            caption="Elbow Method for Selecting K",
            use_container_width=True
        )

with tab3:
    if os.path.exists("silhouette_analysis.png"):
        st.image(
            "silhouette_analysis.png",
            caption="Silhouette Score Comparison",
            use_container_width=True
        )

st.divider()

# ---------------- CUSTOMER DATA ----------------
st.subheader("📁 Customer Segmentation Records")

st.write("Explore the customers assigned to different clusters.")

selected_cluster = st.selectbox(
    "Filter by Cluster",
    ["All Clusters"] + sorted(
        segments["Cluster"].unique().tolist()
    )
)

if selected_cluster == "All Clusters":
    filtered_data = segments
else:
    filtered_data = segments[
        segments["Cluster"] == selected_cluster
    ]

st.dataframe(
    filtered_data,
    use_container_width=True
)

st.write(
    f"Showing {len(filtered_data):,} customer records."
)

# ---------------- DOWNLOAD ----------------
csv_data = filtered_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Segments CSV",
    data=csv_data,
    file_name="customer_segments.csv",
    mime="text/csv"
)

# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "Customer Segmentation Project | Python | Pandas | "
    "Scikit-learn | K-Means | Streamlit"
)

