# 🛡️ NetSentry – Intelligent Network Anomaly Detection System

<p align="center">
  <strong>An Unsupervised Machine Learning-Based Network Behavior Analysis System</strong>
</p>

<p align="center">
  <a href="https://netsentry-nbi.streamlit.app/">🌐 Live Demo</a> •
  <a href="https://github.com/vigneshwaranmanikandan/netsentry">💻 GitHub Repository</a>
</p>

---

## 📌 Project Overview

**NetSentry** is an intelligent network anomaly detection and behavior analysis application developed using Machine Learning and Python.

The system analyses network traffic data to identify unusual behavior, detect potential anomalies, and discover hidden patterns in network activities.

By combining anomaly detection techniques with unsupervised clustering algorithms, NetSentry provides an interactive platform for exploring network traffic and investigating suspicious records.

The application is built using **Python and Streamlit**, offering an interactive dashboard for network traffic analysis, anomaly investigation, pattern discovery, and model evaluation.

## 🎯 Objectives

- Analyse network traffic datasets efficiently.
- Identify unusual network behavior using Machine Learning.
- Discover hidden patterns in network traffic.
- Visualise normal and anomalous network activities.
- Evaluate model performance using standard evaluation metrics.
- Generate downloadable reports for further investigation.

## ✨ Key Features

### 1. Security Dashboard
- Interactive network security dashboard.
- Visualisation of normal and anomalous traffic.
- Anomaly score distribution.
- Identification of top suspicious network records.

### 2. Network Traffic Analysis
- Upload network traffic datasets in CSV format.
- Preview uploaded datasets.
- Analyse network traffic using the trained model.
- Generate anomaly detection results.

### 3. Anomaly Investigation
- Identify records classified as normal or anomalous.
- Filter network traffic based on detection status.
- Investigate suspicious records.
- Examine individual anomaly scores.

### 4. Network Pattern Discovery
- Apply K-Means clustering to discover network traffic groups.
- Use DBSCAN to identify density-based clusters.
- Visualise discovered patterns through interactive scatter plots.
- Evaluate clustering results.

### 5. Single Network Flow Analyzer
- Analyse an individual network flow.
- Upload a CSV containing exactly one network flow.
- Validate the required 42 model input features.
- Display the predicted status and anomaly score.

### 6. Model Evaluation
Evaluate the model using the following metrics when ground-truth labels are available:

- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

**Note:** Ground-truth labels are used exclusively for model evaluation and not for model training.

### 7. Investigation Reports
- Generate complete network traffic analysis reports.
- Download analysed network records in CSV format.
- Export suspicious network records separately.

## 🧠 Machine Learning Techniques

NetSentry incorporates the following machine learning approaches:

| Technique | Purpose |
|---|---|
| Anomaly Detection | Identify unusual network behavior |
| K-Means Clustering | Group similar network traffic patterns |
| DBSCAN Clustering | Discover density-based clusters and outliers |

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Web Framework | Streamlit |
| Model Persistence | Joblib |
| Deployment | Streamlit Community Cloud |
| Version Control | Git & GitHub |

## 🏗️ Project Architecture

```text
NetSentry/
│
├── app.py
│
├── data/
│   └── Dataset files
│
├── models/
│   └── Trained model artifacts
│
├── src/
│   ├── detection.py
│   └── evaluation.py
│
├── test_model.py
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

### Architecture Explanation

- **app.py:** Main Streamlit application and user interface.
- **data/:** Stores network traffic datasets.
- **models/:** Contains trained machine learning model artifacts.
- **src/detection.py:** Handles model loading, input preparation, anomaly detection and pattern discovery.
- **src/evaluation.py:** Contains clustering
