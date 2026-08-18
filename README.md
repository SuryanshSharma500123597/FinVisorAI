# 🛡️ FinVisor AI: AI Financial Guardian & Mentor

> **A Financial Twin-Based System for Personalized Financial Wellness Assessment, Risk Classification, and Actionable Recommendations**

---

## 📌 Project Overview

**FinVisor AI** is an advanced artificial intelligence and machine learning framework designed to evaluate individual and household financial health. Built upon the concept of a **Financial Twin**, the system simulates, analyzes, and predicts financial wellness by executing end-to-end data preprocessing, exploratory data analysis (EDA), feature engineering, proprietary metric calculation, household risk level classification, and automated visual analytics.

The system is optimized for real-world personal finance datasets such as `IndianSpendingHabits.csv` and `Personal_Finance_Dataset.csv`, converting raw transaction and demographic data into actionable insights for personalized financial coaching and automated decision support systems.

---

## ✨ Key Features & Technical Highlights

- 🧹 **Automated Data Cleaning Engine (`DataCleaningPipeline`)**:
  - Duplicate detection and removal with index re-alignment.
  - Smart missing value handling (median imputation for numerical fields, mode imputation for categorical fields).
  - Outlier detection and capping using the Interquartile Range (IQR) method ($\text{IQR Factor} = 1.5$).
  - Strict financial validation rules (converting invalid negative expenditure entries to zero, stripping infinite values).

- ⚙️ **Advanced Feature Engineering (`FeatureEngineering`)**:
  - **Income-Normalized Ratios**: Converts raw spending metrics into percentages of monthly income (`Savings_Ratio`, `Debt_Ratio`, `Disposable_Ratio`, `EatingOut_Ratio`, `Entertainment_Ratio`, `Misc_Ratio`, `Housing_Ratio`, `Groceries_Ratio`, `Transport_Ratio`, `Utilities_Ratio`).
  - **Expense Aggregations**: Segregates spending into `Total_Essential_Expenses` and `Total_Discretionary_Expenses`, deriving `Essential_Expense_Ratio`, `Discretionary_Expense_Ratio`, and `Expense_Coverage_Ratio`.
  - **Behavioral Indicators**: Derives key diagnostic metrics such as `Debt_Burden_Indicator`, `Emergency_Fund_Status`, and `Spending_Balance`.

- 🎯 **Proprietary Novel Financial Metrics (`FinancialMetricsCalculator`)**:
  - **Financial Resilience Score (FRS)**: Gauges emergency adaptability and overall safety net.
  - **Wealth Leakage Index (WLI)**: Measures unoptimized, non-essential, or impulse expenditure patterns.
  - **Financial Burnout Score (FBS)**: Assesses ongoing stress resulting from high debt burdens, lack of savings, dependent pressure, and low disposable buffer.

- ⚠️ **Multi-Tier Risk Classification (`RiskClassifier`)**:
  - Segregates profiles into **Low Risk (🟢)**, **Medium Risk (🟡)**, and **High Risk (🔴)** based on FRS thresholds.
  - Automatically maps each risk tier to tailored financial action items and prioritized recommendations.

- 📊 **Automated Publication-Ready Visualizations (`FinancialVisualization`)**:
  - Generates distribution histograms, kernel density estimation (KDE) curves, metric comparison boxplots, correlation heatmaps, and risk level pie/bar charts saved directly to the `visualizations/` folder.

- 🏗️ **Dual Pipeline Architecture**:
  - **Modular Jupyter Notebook Series** (`src/01_data_loading.ipynb` through `05_novel_metrics.ipynb`) for step-by-step interactive research and modular debugging.
  - **Standalone Production Script** (`ai_financial_guardian_real_data.py`) for reproducible, single-command execution across 1,400+ lines of robust Python code.

---

## 🧮 Novel Financial Formulas

$$\begin{aligned}
\mathbf{Financial\ Resilience\ Score\ (FRS)} &= 0.4 \times \text{Savings\_Ratio} + 0.3 \times \text{Disposable\_Ratio} + 0.3 \times (100 - \text{Debt\_Ratio}) \\[10pt]
\mathbf{Wealth\ Leakage\ Index\ (WLI)} &= 0.4 \times \text{EatingOut\_Ratio} + 0.3 \times \text{Entertainment\_Ratio} + 0.3 \times \text{Misc\_Ratio} \\[10pt]
\mathbf{Financial\ Burnout\ Score\ (FBS)} &= 0.35 \times \text{DebtPressure} + 0.35 \times \text{LowSavings} + 0.15 \times \text{DependentsFactor} + 0.15 \times \text{LowDisposableIncome}
\end{aligned}$$

---

## 🏷️ Risk Level Classification Framework

| Risk Level | FRS Threshold | Status Indicator | Actionable Guidance |
| :--- | :--- | :--- | :--- |
| **Low Risk** | $\text{FRS} \ge 75$ | 🟢 Healthy Financial Status | Focus on long-term wealth building, investment diversification, and 6+ month emergency fund consolidation. |
| **Medium Risk** | $50 \le \text{FRS} < 75$ | 🟡 Moderate Financial Vulnerability | Focus on debt reduction, curbing discretionary spending, and accelerating emergency savings. |
| **High Risk** | $\text{FRS} < 50$ | 🔴 Critical Financial Attention | Urgent budgeting required: eliminate non-essential expenses, prioritize essential needs, and seek debt restructuring. |

---

## 📁 Repository Structure

```
FinVisor AI/
├── README.md                                # Project Documentation
├── .gitignore                               # Git ignore configuration
└── Data Processing Pipeline/
    ├── ai_financial_guardian_real_data.py   # Complete standalone production pipeline
    ├── FinancialTwin_Processed.csv          # Final exported engineered dataset
    ├── config/
    │   └── settings.py                      # Centralized configuration settings & path resolutions
    ├── Dataset/
    │   ├── IndianSpendingHabits.csv         # Raw financial dataset
    │   ├── IndianSpendingHabits_cleaned.csv # Cleaned dataset output
    │   └── Personal_Finance_Dataset.csv     # Secondary reference dataset
    ├── data/
    │   └── interim/
    │       ├── IndianSpendingHabits_features.csv # Intermediate feature-engineered data
    │       └── IndianSpendingHabits_metrics.csv  # Intermediate novel metrics data
    ├── src/
    │   ├── 01_data_loading.ipynb            # Step 1: Ingestion & Schema Mapping
    │   ├── 02_eda.ipynb                     # Step 2: Exploratory Data Analysis
    │   ├── 03_data_cleaning.ipynb           # Step 3: Outlier Capping & Imputation
    │   ├── 04_feature_engineering.ipynb     # Step 4: Financial Ratio Engineering
    │   └── 05_novel_metrics.ipynb           # Step 5: FRS, WLI, & FBS Metric Computation
    └── visualizations/                      # Publication-ready plots & charts
        ├── frs_distribution.png
        ├── wli_distribution.png
        ├── fbs_distribution.png
        ├── correlation_heatmap.png
        ├── risk_level_distribution.png
        └── metrics_comparison.png
```

---

## 🚀 Getting Started

### Prerequisites

Ensure Python **3.10+** is installed along with the required scientific computing libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy
```

### Option 1: Running the Complete Pipeline via Production Script

To execute the entire end-to-end pipeline (Data Loading $\rightarrow$ EDA $\rightarrow$ Cleaning $\rightarrow$ Feature Engineering $\rightarrow$ Metrics Calculation $\rightarrow$ Risk Classification $\rightarrow$ Visualization $\rightarrow$ Export):

```bash
cd "Data Processing Pipeline"
python ai_financial_guardian_real_data.py
```

### Option 2: Interactive Modular Notebook Execution

Navigate to `Data Processing Pipeline/src/` and run the Jupyter notebooks sequentially:

1. `01_data_loading.ipynb`: Verifies paths, imports `config/settings.py`, and standardizes raw column mappings.
2. `02_eda.ipynb`: Evaluates dataset shape, column data types, missing values, duplicates, and numerical distribution.
3. `03_data_cleaning.ipynb`: Applies `DataCleaningPipeline` to generate `IndianSpendingHabits_cleaned.csv`.
4. `04_feature_engineering.ipynb`: Applies `FeatureEngineering` to construct ratio metrics and outputs `IndianSpendingHabits_features.csv`.
5. `05_novel_metrics.ipynb`: Computes `Financial_Resilience_Score`, `Wealth_Leakage_Index`, and `Financial_Burnout_Score`.

---

## 📈 Visual Analytics Generated

The pipeline automatically outputs high-resolution (300 DPI) visual plots in the `visualizations/` directory:

1. **`frs_distribution.png`**: Histogram and KDE density curve for Financial Resilience Score.
2. **`wli_distribution.png`**: Distribution analysis of Wealth Leakage Index across households.
3. **`fbs_distribution.png`**: Distribution analysis of Financial Burnout Score.
4. **`correlation_heatmap.png`**: Multi-variable correlation heatmap evaluating dependencies between financial ratios and risk metrics.
5. **`risk_level_distribution.png`**: Bar chart and proportional pie chart of household risk distribution.
6. **`metrics_comparison.png`**: Box plot comparisons and statistical dispersion of novel financial metrics.

---

## ⚙️ Configuration & Customization

All pipeline hyper-parameters, path configurations, column mappings, metric formula weights, and plot themes are centralized in [`config/settings.py`](file:///e:/FinVisor%20AI/Data%20Processing%20Pipeline/config/settings.py). 

You can easily adjust:
- `IQR_FACTOR` (default: `1.5`)
- `FRS_WEIGHTS`, `WLI_WEIGHTS`, `FBS_WEIGHTS`
- `RISK_THRESHOLDS` (Low: 75+, Medium: 50-74, High: <50)

---

## 🎓 Citation & Research Purpose

This repository forms part of an **AIML Research Project on AI-driven Financial Wellness Assessment & Personal Financial Twins**. The processed dataset (`FinancialTwin_Processed.csv`) serves as a foundation for downstream machine learning tasks, including:
- Predictive financial crisis modeling
- Supervised household risk classification
- Deep reinforcement learning for automated wealth coaching

---

### 👨‍💻 Author
**Suryansh Sharma**  
*Senior Data Scientist / ML Researcher*
