
# Customer Segmentation using K-Means Clustering

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load Dataset
data = pd.read_csv("dataset/online_retail.csv", encoding="ISO-8859-1")

print("Dataset Loaded Successfully!")
print("Original Dataset Shape:", data.shape)

# 2. Clean Dataset
data.columns = data.columns.str.strip()

data = data.dropna(subset=["CustomerID"])

data = data[
    (data["Quantity"] > 0) &
    (data["UnitPrice"] > 0)
].copy()

data["CustomerID"] = data["CustomerID"].astype(int)

data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

# Calculate total purchase amount
data["TotalAmount"] = data["Quantity"] * data["UnitPrice"]

print("Cleaned Dataset Shape:", data.shape)

# 3. Calculate RFM Features
reference_date = data["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = data.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalAmount": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

# Remove invalid values
rfm = rfm[
    (rfm["Recency"] >= 0) &
    (rfm["Frequency"] > 0) &
    (rfm["Monetary"] > 0)
].copy()

print("\nRFM Analysis Completed!")
print("Number of Customers:", len(rfm))
print(rfm.head())

# 4. Handle Skewed Data
rfm["Recency"] = np.log1p(rfm["Recency"])
rfm["Frequency"] = np.log1p(rfm["Frequency"])
rfm["Monetary"] = np.log1p(rfm["Monetary"])

# 5. Standardize Features
scaler = StandardScaler()

scaled_data = scaler.fit_transform(rfm)

# 6. Find Optimal Number of Clusters
inertia = []
silhouette_scores = []

cluster_range = range(2, 9)

for k in cluster_range:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    inertia.append(kmeans.inertia_)
    silhouette_scores.append(
        silhouette_score(scaled_data, labels)
    )

# 7. Elbow Method Graph
plt.figure(figsize=(8, 5))
plt.plot(list(cluster_range), inertia, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(list(cluster_range))
plt.tight_layout()
plt.savefig("elbow_method.png")
plt.close()

# 8. Silhouette Score Graph
plt.figure(figsize=(8, 5))
plt.plot(list(cluster_range), silhouette_scores, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.xticks(list(cluster_range))
plt.tight_layout()
plt.savefig("silhouette_analysis.png")
plt.close()

# 9. Train Final K-Means Model
# Select the cluster count with the best silhouette score.
best_k = list(cluster_range)[
    int(np.argmax(silhouette_scores))
]

print("\nOptimal Number of Clusters:", best_k)

final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = final_model.fit_predict(scaled_data)

# 10. Evaluate Model
final_silhouette = silhouette_score(
    scaled_data,
    rfm["Cluster"]
)

print("\nMODEL EVALUATION")
print("-------------------------")
print("Number of Clusters:", best_k)
print("Silhouette Score:", round(final_silhouette, 4))

# 11. Save Customer Segments
rfm.to_csv("customer_segments.csv")

# 12. Create Cluster Summary
cluster_summary = rfm.groupby("Cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean",
    "Cluster": "count"
}).rename(columns={"Cluster": "CustomerCount"})

# Convert average log values back to original scale
cluster_summary["Recency"] = np.expm1(cluster_summary["Recency"])
cluster_summary["Frequency"] = np.expm1(cluster_summary["Frequency"])
cluster_summary["Monetary"] = np.expm1(cluster_summary["Monetary"])

cluster_summary.to_csv("cluster_summary.csv")

# 13. Cluster Visualization
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title("Customer Segmentation")
plt.xlabel("Log Transformed Purchase Frequency")
plt.ylabel("Log Transformed Monetary Value")
plt.tight_layout()
plt.savefig("customer_clusters.png")
plt.close()

# 14. Save Model and Scaler
joblib.dump(final_model, "kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# 15. Save Model Information
model_info = {
    "optimal_clusters": int(best_k),
    "silhouette_score": float(final_silhouette),
    "total_customers": int(len(rfm))
}

import json

with open("model_info.json", "w") as file:
    json.dump(model_info, file, indent=4)

print("\nCustomer Segmentation Completed Successfully!")
print("Files Saved:")
print("1. kmeans_model.pkl")
print("2. scaler.pkl")
print("3. customer_segments.csv")
print("4. cluster_summary.csv")
print("5. elbow_method.png")
print("6. silhouette_analysis.png")
print("7. customer_clusters.png")
print("8. model_info.json")


