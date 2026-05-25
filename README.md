# 📊 Data Analytics & Machine Learning Portfolio
**Nisarg Bhatt** — nisargbhatt93@gmail.com | [LinkedIn](http://bit.ly/4mjstOO)

> A collection of end-to-end data analytics and machine learning projects covering data cleaning, SQL analysis, business intelligence dashboards, healthcare operations analytics, and customer churn prediction.

---

## 🗂 Projects Overview

| # | Project | Skills Used | Output |
|---|---------|-------------|--------|
| 1 | [Sales Performance Dashboard](#1-sales-performance-dashboard) | Python, Pandas, Matplotlib, NumPy | Multi-panel BI Dashboard |
| 2 | [SQL Business Analysis](#2-sql-business-analysis) | SQLite, SQL (CTEs, Window Functions), Pandas | Query Results + Chart |
| 3 | [Healthcare Analytics](#3-healthcare-analytics) | Python, Pandas, Data Cleaning, Matplotlib | Operations Dashboard |
| 4 | [Customer Churn Prediction](#4-customer-churn-prediction) | Scikit-learn, Feature Engineering, ML Evaluation | Model Report + Charts |

---

## ⚙️ Setup & Installation

### Requirements
- Python 3.8 or higher
- pip (comes with Python)

### Install Dependencies
Clone the repository and install all required libraries in one command:

```bash
git clone https://github.com/Nisuu27/data-analytics-portfolio.git
cd data-analytics-portfolio
pip install -r requirements.txt
```

---

## 📁 Repository Structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── project1_sales_dashboard.py
├── project2_sql_analysis.py
├── project3_healthcare_analytics.py
├── project4_churn_prediction.py
└── outputs/
    ├── project1_sales_dashboard.png
    ├── project2_sql_analysis.png
    ├── project3_healthcare_analytics.png
    └── project4_churn_prediction.png
```

---

## 1. Sales Performance Dashboard

**File:** `project1_sales_dashboard.py`

### Overview
An interactive Power BI-style dashboard analyzing 5,000 simulated sales transactions across 2 years, 5 regions, and 5 product categories.

### What It Does
- Generates a realistic synthetic sales dataset with seasonal patterns and regional variation
- Computes KPIs: Total Revenue, Total Profit, Profit Margin, Units Sold, Average Order Value
- Builds a 6-panel dashboard covering monthly trends, category performance, regional share, top products, and year-over-year comparison

### Key Techniques
- Synthetic data generation with NumPy (seasonality, category-level margins)
- Aggregation and groupby operations with Pandas
- Multi-panel matplotlib figure using `GridSpec`
- Custom dark-theme dashboard styling

### How to Run
```bash
python project1_sales_dashboard.py
```

### Output
`project1_sales_dashboard.png` — saved to the same folder as the script.

---

## 2. SQL Business Analysis

**File:** `project2_sql_analysis.py`

### Overview
Demonstrates advanced SQL querying against a normalized relational database built entirely in-memory using SQLite. Covers customer behaviour, product performance, and revenue trends.

### What It Does
- Creates 3 normalized tables: `customers`, `products`, `orders`
- Seeds the database with 200 customers, 16 products, and 3,000 orders
- Runs 6 SQL queries of increasing complexity

### SQL Queries Included

| Query | Technique Used |
|-------|---------------|
| Monthly Revenue Trend | `GROUP BY`, `SUM`, `COUNT` |
| Top 10 Products by Revenue | `JOIN`, `ORDER BY`, `LIMIT` |
| Revenue by Customer Segment | Multi-table `JOIN`, aggregation |
| Customer Lifetime Value | `CTE` + `RANK() OVER PARTITION BY` |
| Month-over-Month Growth | `LAG()` window function |
| Repeat Purchase Rate | Nested `CTE`, `CASE WHEN`, `COUNT() OVER` |

### How to Run
```bash
python project2_sql_analysis.py
```

### Output
- All 6 query result tables printed to the terminal
- `project2_sql_analysis.png` — 5-panel visualization of key findings

---

## 3. Healthcare Analytics

**File:** `project3_healthcare_analytics.py`

### Overview
Analyzes simulated hospital operations data across 7 departments, 3 shifts, and 4 triage priority levels over 18 months to identify wait time bottlenecks and support process improvement.

### What It Does
- Generates 8,000 synthetic patient visit records with realistic wait time distributions
- Introduces ~3% dirty data (nulls, negatives, out-of-range values) and cleans it
- Performs bottleneck analysis: by department, shift, day of week, and priority level
- Checks compliance against clinical triage time targets

### Data Cleaning Steps
1. Fill missing wait times with department-level median
2. Clip negative wait times to a minimum of 1 minute
3. Replace out-of-range satisfaction scores with the median

### Key Analyses
- Average wait time by department (with standard deviation)
- Monthly wait time trend
- Shift performance comparison (wait time + satisfaction)
- Triage target breach rate by priority level
- Department × Day-of-Week wait time heatmap

### How to Run
```bash
python project3_healthcare_analytics.py
```

### Output
- Cleaning summary and stats printed to terminal
- `project3_healthcare_analytics.png` — 5-panel operations dashboard

---

## 4. Customer Churn Prediction

**File:** `project4_churn_prediction.py`

### Overview
An end-to-end machine learning pipeline that predicts customer churn using a telecom-style dataset. Trains and compares three classifiers, identifies key churn drivers, and produces a full evaluation report.

### What It Does
- Generates 5,000 synthetic customer records with realistic churn drivers (contract type, tenure, complaints, satisfaction)
- Engineers 5 new features from raw columns
- Trains and evaluates 3 models using cross-validation

### Models Trained

| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline linear classifier, uses `StandardScaler` |
| Random Forest | 200 trees, depth-limited to prevent overfitting |
| Gradient Boosting | 200 estimators, learning rate 0.05 |

### Evaluation Metrics
- ROC-AUC (test set + 5-fold cross-validation)
- F1 Score, Precision, Recall
- Confusion Matrix
- Precision-Recall Curve

### Feature Engineering
| Feature | Description |
|---------|-------------|
| `TotalCharges` | Monthly charges × tenure |
| `ChargePerProduct` | Monthly charges ÷ number of products |
| `EngagementScore` | Count of active services (internet + phone + streaming) |
| `ComplaintsPerMonth` | Complaints normalized by tenure length |
| `IsLongTerm` | Binary flag for customers with > 24 months tenure |

### How to Run
```bash
python project4_churn_prediction.py
```
> ⏱ Note: This script takes 30–60 seconds due to training 3 models with cross-validation.

### Output
- Model evaluation metrics printed to terminal for all 3 classifiers
- `project4_churn_prediction.png` — 7-panel ML evaluation report

---

## 🛠 Technologies Used

| Category | Tools |
|----------|-------|
| Languages | Python, SQL |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn (RandomForest, GradientBoosting, LogisticRegression) |
| Visualization | Matplotlib |
| Database | SQLite (via Python's built-in `sqlite3`) |
| Environment | VS Code, Python 3.8+ |

---

## 📬 Contact

**Nisarg Bhatt**
- Email: nisargbhatt93@gmail.com
- LinkedIn: [http://bit.ly/4mjstOO](http://bit.ly/4mjstOO)
