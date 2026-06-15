<div align="center">

# 📊 DataLens Analytics Platform

### Automated Data Visualization & AI-Powered Insight System

![Python](https://img.shields.io/badge/Python-3.10+-1C1C1E?style=for-the-badge&logo=python&logoColor=B8963E)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-1C1C1E?style=for-the-badge&logo=streamlit&logoColor=B8963E)
![Plotly](https://img.shields.io/badge/Plotly-5.20+-1C1C1E?style=for-the-badge&logo=plotly&logoColor=B8963E)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-1C1C1E?style=for-the-badge&logo=scikit-learn&logoColor=B8963E)
![License](https://img.shields.io/badge/License-MIT-B8963E?style=for-the-badge)

**Upload any CSV → Full automated analytics pipeline in seconds**

[Features](#-features) · [Demo](#-demo) · [Installation](#-installation) · [Usage](#-usage) · [Architecture](#-architecture) · [Screenshots](#-screenshots)

---

</div>

## 🎯 Overview

**DataLens Analytics** is a production-grade, fully automated data analytics platform built with Python and Streamlit. Upload any CSV dataset and the system automatically runs a complete analytics pipeline — from data cleaning to machine learning clustering to AI-generated insights — with zero configuration required.

Built as an Open Ended Lab (OEL) project for **AIN-375L Data Visualization Lab** at **Iqra University, Islamabad** — but designed to be a real portfolio-quality tool.

---

## ✨ Features

### 🔄 Automated Pipeline
- **Smart CSV parsing** — auto-detects encoding, separator, column types
- **Intelligent preprocessing** — missing values, duplicates, outliers handled automatically
- **Feature engineering** — datetime decomposition, quartile bins, ratio features, cyclic encoding
- **Dataset health score** — 0–100 quality rating with component breakdown

### 📊 16+ Chart Types (Auto-generated)
| Chart | Chart | Chart | Chart |
|-------|-------|-------|-------|
| Distribution Histogram | Correlation Heatmap | Scatter + Trendline | Box Plot |
| Donut / Pie Chart | Time Series Line | Activity Heatmap | Violin Plot |
| Treemap | Pair Plot | Stacked Bar | Histogram Grid |
| Funnel Chart | Word Cloud | Geospatial Map | Bubble Chart |

### 🎨 Custom Chart Builder
- **14 chart types** with intelligent axis filtering
- Only shows **valid columns** for each axis based on data type
- Column info badges (dtype, unique count) on every selector
- Extra options (aggregation, bins, trendline, top N, bubble size)

### 🤖 AI-Powered Insights — 3 Providers
| Provider | Model | Cost |
|----------|-------|------|
| 🟠 Anthropic Claude | claude-sonnet-4-6 | Pay per use |
| 🟢 OpenAI | GPT-4o-mini | Pay per use |
| 🔵 Google Gemini | Gemini 1.5 Flash | Free tier available |
| ⚡ Rule-Based | Built-in templates | Always free |

### 🔬 Advanced Analytics
- **K-Means Clustering** — Elbow method + Silhouette score validation + PCA 2D/3D projection
- **RFM Segmentation** — Auto-detected from column names (Champions → Lost)
- **Statistical Tests** — Shapiro-Wilk, Chi-Square, T-test, ANOVA, Q-Q plots
- **Time Series** — Trend detection, seasonal decomposition, anomaly detection, linear forecast
- **Smart Pair Suggestions** — Scores all column combinations for best scatter plot pairs

### 📤 Export
- **Word Report (.docx)** — Full professional report with charcoal + gold theme
- **PDF Report (.pdf)** — ReportLab-generated matching design
- **Cleaned CSV** — Download preprocessed + feature-engineered dataset

### 🔒 Security & Privacy
- No data stored — session-only processing
- PII detection (emails, phones, SSNs, credit cards) on upload
- API keys stored in session state only — never written to disk
- AI mode sends only column names + summary stats — never raw data
- Rate limiting: 20 AI calls per 60 seconds
- File validation: type, size (100MB max), content sanity checks

---

## 🚀 Demo

> Upload the included `demo_dataset.csv` to see all features activate simultaneously.

The demo dataset is engineered to trigger:
- ✅ Time series module (datetime column)
- ✅ Geospatial map (lat/lng columns)
- ✅ Word cloud (text review column)
- ✅ RFM segmentation (customer/value/date pattern)
- ✅ All 16+ chart types
- ✅ Statistical tests across numeric + categorical columns
- ✅ K-Means clustering with 4 natural clusters

---

## 💻 Installation

### Option 1 — One Click (Windows)
```
Double-click launch.bat
```
Automatically creates venv, installs all dependencies, clears cache, opens browser.

### Option 2 — Manual
```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/datalens-analytics.git
cd datalens-analytics

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Mac/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run
streamlit run app.py
```

Opens at **http://localhost:8501**

### Requirements
- Python 3.10+
- 4GB RAM recommended for large datasets
- Internet connection (for AI insight providers)

---

## 📖 Usage

### 1. Upload
Drop any CSV or TSV file (up to 100MB) onto the upload area.

### 2. Configure (Sidebar)
- Choose **AI Insight Provider** or use free Rule-Based mode
- Toggle preprocessing options
- Enable/disable analytics modules

### 3. Explore
Navigate through the 13 automated sections:
1. Upload & Validation
2. Preprocessing & Cleaning
3. Feature Engineering
4. Exploratory Data Analysis
5. Smart X/Y Pair Suggestions
6. Visualizations & Insights
7. Clustering & RFM Segmentation
8. Statistical Analysis
9. Time Series Analysis
10. Executive Narrative
11. Insight Summary Table
12. **Custom Chart Builder** ← Build your own charts
13. Export Report

### 4. Custom Charts
Select chart type → Valid columns auto-populate each axis → Build → Get AI insight.

### 5. Export
Generate Word or PDF report with all insights, statistical results, and decision summary.

---

## 🏗️ Architecture

```
datalens-analytics/
├── app.py                      ← Main Streamlit app (897 lines)
├── launch.bat                  ← One-click Windows launcher
├── requirements.txt
├── demo_dataset.csv            ← Demo data (triggers all features)
├── modules/
│   ├── security.py             ← PII detection, API key vault, rate limiting
│   ├── loader.py               ← CSV parsing, column intelligence
│   ├── preprocessor.py         ← Cleaning, missing values, outliers
│   ├── feature_engineer.py     ← Datetime features, bins, ratios, cyclic
│   ├── eda.py                  ← Stats, correlation, health score, narrative
│   ├── visualizer.py           ← 16+ auto-generated Plotly charts
│   ├── custom_chart.py         ← Interactive custom chart builder (14 types)
│   ├── insights.py             ← Rule-based insight engine
│   ├── ai_providers.py         ← Claude + OpenAI + Gemini unified interface
│   ├── clustering.py           ← K-Means, Elbow, Silhouette, PCA, RFM
│   ├── stats_tests.py          ← Shapiro-Wilk, Chi-Square, T-test, ANOVA
│   ├── timeseries.py           ← Trend, decomposition, anomaly, forecast
│   ├── smart_pairs.py          ← Auto X/Y pair scoring & recommendation
│   └── exporter.py             ← PDF + Word report generation
└── assets/
    └── style.css               ← Charcoal + gold professional theme
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI Framework | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (KMeans, PCA, StandardScaler) |
| Statistics | SciPy (Shapiro-Wilk, Chi-Square, T-test, ANOVA) |
| NLP | WordCloud |
| AI Providers | Anthropic, OpenAI, Google Generative AI |
| Export | python-docx, ReportLab |
| Geospatial | Folium, Plotly Mapbox |
| Security | chardet, session-scoped key storage |

---

## 📸 Screenshots

> *Add screenshots of your running app here*

| Upload & EDA | Visualizations | Custom Builder |
|---|---|---|
| ![EDA]() | ![Charts]() | ![Builder]() |

| Clustering | Time Series | Export |
|---|---|---|
| ![Cluster]() | ![TS]() | ![Export]() |

---

## 🎓 Academic Context

| Field | Detail |
|-------|--------|
| Course | AIN-375L — Data Visualization Lab |
| University | Iqra University, Islamabad |
| Semester | Spring 2026 |
| Type | Open Ended Lab (OEL) |
| Instructor | Abdul Baqi Malik |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

<div align="center">

**Built with ❤️ using Python & Streamlit**

⭐ Star this repo if you found it useful!

</div>
