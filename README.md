# Customer Segmentation Using K-Means Clustering

## Project Overview
This project applies the K-Means Clustering algorithm to segment retail store customers based on their purchasing behaviour. It uses RFM (Recency, Frequency, Monetary) analysis to identify different customer groups.

## Objectives
- Analyze customer purchasing history.
- Calculate Recency, Frequency and Monetary values.
- Group customers using K-Means clustering.
- Identify customer purchasing patterns.
- Visualize customer segments through an interactive dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Machine Learning Algorithm
**K-Means Clustering** is an unsupervised machine learning algorithm that groups customers into clusters based on similarities in their purchasing behaviour.

## RFM Analysis
- **Recency:** Number of days since the customer's last purchase.
- **Frequency:** Number of unique purchase invoices.
- **Monetary:** Total amount spent by the customer.

## Project Structure
```text
Customer-Segmentation-KMeans/
├── dataset/
│   └── online_retail.csv
├── train_model.py
├── app.py
├── kmeans_model.pkl
├── scaler.pkl
├── customer_segments.csv
├── cluster_summary.csv
├── model_info.json
├── elbow_method.png
├── silhouette_analysis.png
├── customer_clusters.png
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train_model.py
```

## Run the Dashboard

```bash
streamlit run app.py
```

## Features
- Customer segmentation using K-Means.
- RFM-based customer analysis.
- Optimal cluster selection.
- Silhouette score evaluation.
- Customer cluster visualization.
- Interactive Streamlit dashboard.
- Customer cluster prediction.
- CSV download functionality.

## Applications
- Customer relationship management.
- Targeted marketing campaigns.
- Customer loyalty programs.
- Retail business analytics.
- Customer retention strategies.

## Conclusion
This project demonstrates how unsupervised machine learning can help retail businesses understand customer purchasing patterns and develop data-driven marketing strategies.

