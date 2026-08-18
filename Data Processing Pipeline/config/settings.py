# config/settings.py
"""
AI Financial Guardian & Mentor - Configuration Settings
========================================================
Central configuration for the Financial Twin Data Pipeline.

Folder Structure:
    E:\FinVisor AI\Data Processing Pipeline\
    ├── Dataset\                        → Source data (CSV files)
    ├── config\                         → This file
    ├── src\                            → Python code modules
    ├── data\
    │   ├── interim\                    → Intermediate files
    │   └── processed\                  → Final output
    └── visualizations\                 → Charts & graphs
"""

import os

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Pipeline root = folder where this settings.py is located
PIPELINE_ROOT = os.path.dirname(os.path.abspath(__file__))

# Move up one level to get to Data Processing Pipeline root
PROJECT_ROOT = os.path.dirname(PIPELINE_ROOT)

# Source data folder (where your CSV files are)
DATASET_DIR = os.path.join(PROJECT_ROOT, "Dataset")

# Output folders
CONFIG_DIR = PIPELINE_ROOT
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INTERIM_DIR = os.path.join(DATA_DIR, "interim")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
VISUALIZATION_DIR = os.path.join(PROJECT_ROOT, "visualizations")

# Create all necessary folders
for folder in [SRC_DIR, INTERIM_DIR, PROCESSED_DIR, VISUALIZATION_DIR]:
    os.makedirs(folder, exist_ok=True)

# =============================================================================
# SOURCE DATA FILE
# =============================================================================

# Your main dataset - just put the CSV file in the Dataset folder!
SOURCE_DATA_FILE = "IndianSpendingHabits.csv"
SOURCE_DATA_PATH = os.path.join(DATASET_DIR, SOURCE_DATA_FILE)

# =============================================================================
# OUTPUT FILENAMES
# =============================================================================

# Intermediate processing files (optional, can delete later)
INTERIM_CLEANED = "01_cleaned_data.csv"
INTERIM_ENGINEERED = "02_engineered_data.csv"
INTERIM_METRICS = "03_metrics_data.csv"
INTERIM_RISK = "04_risk_data.csv"

# Final processed dataset
FINAL_OUTPUT_FILE = "FinancialTwin_Processed.csv"

# Visualization files
VIS_FRS = "frs_distribution.png"
VIS_WLI = "wli_distribution.png"
VIS_FBS = "fbs_distribution.png"
VIS_CORR = "correlation_heatmap.png"
VIS_RISK = "risk_level_distribution.png"
VIS_COMP = "metrics_comparison.png"

# =============================================================================
# COLUMN MAPPINGS
# =============================================================================

# Original column → Standardized name
COLUMN_MAPPING = {
    'Income': 'Monthly_Income',
    'Rent': 'Housing_Expense'
}

# Financial columns for validation
FINANCIAL_COLUMNS = [
    'Monthly_Income', 'Desired_Savings', 'Loan_Repayment', 'Disposable_Income',
    'Eating_Out', 'Entertainment', 'Miscellaneous', 'Housing_Expense',
    'Groceries', 'Transport', 'Utilities', 'Healthcare', 'Insurance', 'Education'
]

# Ratio features to create
RATIO_FEATURES = {
    'Savings_Ratio': 'Desired_Savings',
    'Debt_Ratio': 'Loan_Repayment',
    'Disposable_Ratio': 'Disposable_Income',
    'EatingOut_Ratio': 'Eating_Out',
    'Entertainment_Ratio': 'Entertainment',
    'Misc_Ratio': 'Miscellaneous',
    'Housing_Ratio': 'Housing_Expense',
    'Groceries_Ratio': 'Groceries',
    'Transport_Ratio': 'Transport',
    'Utilities_Ratio': 'Utilities'
}

# =============================================================================
# NOVEL METRIC FORMULAS
# =============================================================================

# Financial Resilience Score (FRS)
# Formula: FRS = 0.4 × Savings_Ratio + 0.3 × Disposable_Ratio + 0.3 × (100 − Debt_Ratio)
FRS_WEIGHTS = {'Savings_Ratio': 0.4, 'Disposable_Ratio': 0.3, 'Debt_Ratio': 0.3}

# Wealth Leakage Index (WLI)
# Formula: WLI = 0.4 × EatingOut_Ratio + 0.3 × Entertainment_Ratio + 0.3 × Misc_Ratio
WLI_WEIGHTS = {'EatingOut_Ratio': 0.4, 'Entertainment_Ratio': 0.3, 'Misc_Ratio': 0.3}

# Financial Burnout Score (FBS)
# Formula: FBS = 0.35×DebtPressure + 0.35×LowSavings + 0.15×DependentsFactor + 0.15×LowDisposableIncome
FBS_WEIGHTS = {'DebtPressure': 0.35, 'LowSavings': 0.35, 'DependentsFactor': 0.15, 'LowDisposableIncome': 0.15}

# =============================================================================
# RISK CLASSIFICATION
# =============================================================================

RISK_THRESHOLDS = {
    'Low Risk': 75,
    'Medium Risk': 50,
    'High Risk': 0
}

RISK_ENCODING = {'Low Risk': 0, 'Medium Risk': 1, 'High Risk': 2}

RECOMMENDATIONS = {
    'Low Risk': {
        'status': '✅ Healthy Financial Status',
        'priority': 'Long-term wealth building',
        'suggestions': [
            'Maintain current savings discipline',
            'Consider increasing retirement contributions',
            'Explore investment diversification',
            'Build emergency fund to 6+ months',
            'Review insurance coverage'
        ]
    },
    'Medium Risk': {
        'status': '⚠️ Moderate Financial Vulnerability',
        'priority': 'Debt management and savings acceleration',
        'suggestions': [
            'Review and reduce discretionary spending',
            'Accelerate debt repayment',
            'Increase emergency fund contributions',
            'Consider refinancing high-interest loans'
        ]
    },
    'High Risk': {
        'status': '🚨 Critical Financial Attention Required',
        'priority': 'Urgent debt reduction and expense control',
        'suggestions': [
            'Immediate review of all expenses',
            'Prioritize essential needs over wants',
            'Create and stick to strict budget',
            'Seek debt counseling services',
            'Consider income enhancement options'
        ]
    }
}

# =============================================================================
# DATA CLEANING PARAMETERS
# =============================================================================

IQR_FACTOR = 1.5
OUTLIER_METHOD = 'cap'
MISSING_STRATEGY = 'median'
MAX_EXPENSE_RATIO = 2.0

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================

PLOT_STYLE = 'seaborn-v0_8-whitegrid'
FIGURE_SIZE = (14, 5)
FONT_SIZE = 12
DPI = 300

COLORS = {
    'frs': '#2E86AB',
    'wli': '#E94F37',
    'fbs': '#F39237',
    'low_risk': '#28A745',
    'medium_risk': '#FFC107',
    'high_risk': '#DC3545'
}

# =============================================================================
# REPRODUCIBILITY
# =============================================================================

RANDOM_SEED = 42

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_interim_path(filename):
    return os.path.join(INTERIM_DIR, filename)

def get_processed_path(filename):
    return os.path.join(PROCESSED_DIR, filename)

def get_visualization_path(filename):
    return os.path.join(VISUALIZATION_DIR, filename)

# =============================================================================
# VERIFICATION (Run this file to check setup)
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("📋 PIPELINE CONFIGURATION VERIFICATION")
    print("=" * 60)
    
    print(f"\n📂 PROJECT STRUCTURE:")
    print(f"   Project Root: {PROJECT_ROOT}")
    print(f"   Config Dir:   {CONFIG_DIR}")
    print(f"   Source Code:  {SRC_DIR}")
    print(f"   Dataset:      {DATASET_DIR}")
    
    print(f"\n📁 OUTPUT DIRECTORIES:")
    print(f"   Interims:  {INTERIM_DIR}")
    print(f"   Processed: {PROCESSED_DIR}")
    print(f"   Visuals:   {VISUALIZATION_DIR}")
    
    print(f"\n📄 SOURCE DATA:")
    print(f"   Path: {SOURCE_DATA_PATH}")
    print(f"   Exists: {'✅ YES' if os.path.exists(SOURCE_DATA_PATH) else '❌ NO - Put CSV in Dataset folder!'}")
    
    print(f"\n⚙️  SETTINGS:")
    print(f"   IQR Factor: {IQR_FACTOR}")
    print(f"   Outlier Method: {OUTLIER_METHOD}")
    print(f"   Random Seed: {RANDOM_SEED}")
    
    print("\n" + "=" * 60)
    if os.path.exists(SOURCE_DATA_PATH):
        print("✅ Everything is ready! Run the pipeline.")
    else:
        print("⚠️  Copy your CSV file to: Dataset\\")
    print("=" * 60)