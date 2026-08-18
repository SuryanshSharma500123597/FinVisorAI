"""
================================================================================
AI Financial Guardian & Mentor: A Financial Twin-Based System
for Personalized Financial Wellness Assessment and Recommendation

*** OPTIMIZED FOR INDIANSPENDINGHABITS.CSV ***
================================================================================

Project: Final Year AIML Research Project
Dataset: IndianSpendingHabits.csv
Objective: Complete Data Preprocessing and Feature Engineering Pipeline

Author: Senior Data Scientist / ML Researcher
Date: June 2026

================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from scipy import stats

# Configure visualization style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("✅ All libraries imported successfully!")
print(f"   NumPy version: {np.__version__}")
print(f"   Pandas version: {pd.__version__}")
print(f"   Matplotlib version: {plt.matplotlib.__version__}")
print(f"   Seaborn version: {sns.__version__}")


# ================================================================================
# SECTION 1: DATA LOADING
# ================================================================================

def load_dataset(filepath):
    """
    Load the financial habits dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
        
    Raises:
    -------
    FileNotFoundError
        If the file does not exist
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded successfully!")
        print(f"   File: {filepath}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"⚠️  File not found: {filepath}")


# Load the actual dataset
df_raw = load_dataset('IndianSpendingHabits.csv')

print(f"\n📊 Dataset Shape: {df_raw.shape}")
print(f"   Rows: {df_raw.shape[0]:,}")
print(f"   Columns: {df_raw.shape[1]}")


# ================================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ================================================================================

class ExploratoryDataAnalysis:
    """
    A class to perform comprehensive EDA on the financial dataset.
    """
    
    def __init__(self, df):
        """Initialize EDA with the dataset."""
        self.df = df
        self.analysis_results = {}
    
    def display_shape(self):
        """Display the shape of the dataset."""
        print("\n" + "=" * 60)
        print("📐 DATASET DIMENSIONS")
        print("=" * 60)
        print(f"   Total Records (Rows): {self.df.shape[0]:,}")
        print(f"   Total Features (Columns): {self.df.shape[1]}")
        print(f"   Memory Usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        return self.df.shape
    
    def display_columns(self):
        """Display all column names with their data types."""
        print("\n" + "=" * 60)
        print("📋 COLUMN OVERVIEW")
        print("=" * 60)
        
        col_info = pd.DataFrame({
            'Column_Name': self.df.columns,
            'Data_Type': self.df.dtypes.values,
            'Non_Null_Count': self.df.count().values,
            'Null_Count': self.df.isnull().sum().values,
            'Unique_Values': self.df.nunique().values
        })
        
        print(col_info.to_string(index=False))
        return col_info
    
    def check_data_types(self):
        """Analyze and display data type distribution."""
        print("\n" + "=" * 60)
        print("🔢 DATA TYPE DISTRIBUTION")
        print("=" * 60)
        
        dtype_counts = self.df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            cols = self.df.select_dtypes(include=[dtype]).columns.tolist()
            print(f"\n   {dtype}: {count} columns")
            print(f"      → {cols}")
        
        return dtype_counts
    
    def check_missing_values(self):
        """Identify and display missing values."""
        print("\n" + "=" * 60)
        print("❓ MISSING VALUES ANALYSIS")
        print("=" * 60)
        
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing_Count': missing.values,
            'Missing_Percentage': missing_pct.values
        })
        missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values(
            'Missing_Percentage', ascending=False
        )
        
        if len(missing_df) > 0:
            print(f"   Total columns with missing values: {len(missing_df)}")
            print("\n   Missing Value Details:")
            print(missing_df.to_string(index=False))
        else:
            print("   ✅ No missing values found in the dataset!")
        
        self.analysis_results['missing_values'] = missing_df
        return missing_df
    
    def check_duplicates(self):
        """Detect and display duplicate records."""
        print("\n" + "=" * 60)
        print("🔄 DUPLICATE RECORDS ANALYSIS")
        print("=" * 60)
        
        duplicate_count = self.df.duplicated().sum()
        duplicate_pct = (duplicate_count / len(self.df) * 100).round(2)
        
        print(f"   Total Duplicate Records: {duplicate_count:,}")
        print(f"   Percentage of Duplicates: {duplicate_pct}%")
        
        self.analysis_results['duplicates'] = duplicate_count
        return duplicate_count
    
    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics."""
        print("\n" + "=" * 60)
        print("📊 SUMMARY STATISTICS")
        print("=" * 60)
        
        # Numerical summary
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        print("\n   A. Numerical Columns Summary:")
        numeric_summary = self.df[numeric_cols].describe().T
        numeric_summary['range'] = numeric_summary['max'] - numeric_summary['min']
        print(numeric_summary.round(2).to_string())
        
        # Categorical summary
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            print("\n   B. Categorical Columns Summary:")
            for col in categorical_cols:
                print(f"\n   Column: {col}")
                print(f"   Unique Values: {self.df[col].nunique()}")
                print(f"   Value Distribution:")
                value_counts = self.df[col].value_counts()
                for val, count in value_counts.items():
                    print(f"      - {val}: {count:,} ({count/len(self.df)*100:.1f}%)")
        
        self.analysis_results['summary_stats'] = numeric_summary
        return numeric_summary
    
    def run_full_eda(self):
        """Run complete EDA pipeline."""
        print("\n" + "=" * 60)
        print("🚀 STARTING EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        self.display_shape()
        self.display_columns()
        self.check_data_types()
        self.check_missing_values()
        self.check_duplicates()
        self.generate_summary_statistics()
        
        print("\n" + "=" * 60)
        print("✅ EDA COMPLETE")
        print("=" * 60)
        
        return self.analysis_results


# Initialize and run EDA
eda = ExploratoryDataAnalysis(df_raw)
eda_results = eda.run_full_eda()


# ================================================================================
# SECTION 3: DATA CLEANING PIPELINE
# ================================================================================

class DataCleaningPipeline:
    """
    A comprehensive data cleaning pipeline for financial datasets.
    """
    
    def __init__(self, df):
        """Initialize the data cleaning pipeline."""
        self.df = df.copy()
        
        # Map actual column names to standardized names
        self.column_mapping = {
            'Income': 'Monthly_Income',
            'Rent': 'Housing_Expense'
        }
        
        # Rename columns for consistency
        self.df = self.df.rename(columns=self.column_mapping)
        
        # Define financial columns for validation (using standardized names)
        self.financial_columns = [
            'Monthly_Income', 'Desired_Savings', 'Loan_Repayment', 'Disposable_Income',
            'Eating_Out', 'Entertainment', 'Miscellaneous', 'Housing_Expense', 'Groceries',
            'Transport', 'Utilities', 'Healthcare', 'Insurance', 'Education'
        ]
        
        # Keep only existing columns
        self.financial_columns = [c for c in self.financial_columns if c in self.df.columns]
        
        self.cleaning_log = {
            'initial_shape': df.shape,
            'duplicates_removed': 0,
            'missing_values_filled': {},
            'outliers_capped': {},
            'invalid_values_corrected': {}
        }
    
    def remove_duplicates(self, subset=None, keep='first'):
        """Remove duplicate records from the dataset."""
        print("\n" + "=" * 60)
        print("🧹 STEP 1: REMOVING DUPLICATES")
        print("=" * 60)
        
        initial_count = len(self.df)
        duplicates_mask = self.df.duplicated(subset=subset, keep=keep)
        duplicate_count = duplicates_mask.sum()
        
        self.df = self.df[~duplicates_mask].reset_index(drop=True)
        self.cleaning_log['duplicates_removed'] = duplicate_count
        
        print(f"   Initial records: {initial_count:,}")
        print(f"   Duplicates found: {duplicate_count:,}")
        print(f"   Records after cleaning: {len(self.df):,}")
        print(f"   Reduction: {duplicate_count/initial_count*100:.2f}%")
        
        return self.df
    
    def handle_missing_values(self, strategy='smart'):
        """Handle missing values with multiple strategies."""
        print("\n" + "=" * 60)
        print("🧹 STEP 2: HANDLING MISSING VALUES")
        print("=" * 60)
        
        missing_cols = self.df.columns[self.df.isnull().any()].tolist()
        
        if not missing_cols:
            print("   ✅ No missing values to handle!")
            return self.df
        
        print(f"   Columns with missing values: {len(missing_cols)}")
        
        for col in missing_cols:
            missing_count = self.df[col].isnull().sum()
            
            if self.df[col].dtype in ['int64', 'float64']:
                fill_value = self.df[col].median()
                method = 'median'
            else:
                fill_value = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else 'Unknown'
                method = 'mode'
            
            self.df[col] = self.df[col].fillna(fill_value)
            
            self.cleaning_log['missing_values_filled'][col] = {
                'count': missing_count,
                'method': method,
                'value': fill_value
            }
            
            print(f"\n   Column: {col}")
            print(f"      Missing count: {missing_count}")
            print(f"      Strategy: {method}")
            if fill_value is not None:
                print(f"      Fill value: {fill_value:.2f}")
        
        print(f"\n   Total missing values remaining: {self.df.isnull().sum().sum()}")
        
        return self.df
    
    def detect_outliers_iqr(self, column, factor=1.5):
        """Detect outliers using the IQR (Interquartile Range) method."""
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        
        return {
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'outlier_count': len(outliers),
            'outlier_percentage': len(outliers) / len(self.df) * 100
        }
    
    def handle_outliers(self, method='cap', factor=1.5):
        """Handle outliers detected using IQR method."""
        print("\n" + "=" * 60)
        print("🧹 STEP 3: HANDLING OUTLIERS (IQR METHOD)")
        print("=" * 60)
        print(f"   IQR Factor: {factor}")
        print(f"   Method: {method.upper()}")
        
        total_outliers = 0
        
        for col in self.financial_columns:
            if col not in self.df.columns:
                continue
                
            outlier_stats = self.detect_outliers_iqr(col, factor)
            
            if outlier_stats['outlier_count'] > 0:
                total_outliers += outlier_stats['outlier_count']
                
                if method == 'cap':
                    self.df[col] = self.df[col].clip(
                        lower=outlier_stats['lower_bound'],
                        upper=outlier_stats['upper_bound']
                    )
                    self.cleaning_log['outliers_capped'][col] = outlier_stats
                    
                elif method == 'remove':
                    mask = (self.df[col] >= outlier_stats['lower_bound']) & \
                           (self.df[col] <= outlier_stats['upper_bound'])
                    self.df = self.df[mask]
                    self.cleaning_log['outliers_capped'][col] = outlier_stats
                
                print(f"\n   {col}:")
                print(f"      Outliers detected: {outlier_stats['outlier_count']} ({outlier_stats['outlier_percentage']:.2f}%)")
                print(f"      Lower bound: {outlier_stats['lower_bound']:.2f}")
                print(f"      Upper bound: {outlier_stats['upper_bound']:.2f}")
        
        print(f"\n   Total outliers processed: {total_outliers:,}")
        print(f"   Records after outlier handling: {len(self.df):,}")
        
        return self.df
    
    def validate_financial_columns(self):
        """Ensure all financial columns contain valid values."""
        print("\n" + "=" * 60)
        print("🧹 STEP 4: VALIDATING FINANCIAL COLUMNS")
        print("=" * 60)
        
        validation_issues = 0
        
        for col in self.financial_columns:
            if col not in self.df.columns:
                continue
            
            # Check for negative values
            negative_count = (self.df[col] < 0).sum()
            if negative_count > 0:
                self.df.loc[self.df[col] < 0, col] = 0
                validation_issues += negative_count
                self.cleaning_log['invalid_values_corrected'][col] = {'negative_to_zero': negative_count}
                print(f"   {col}: Converted {negative_count} negative values to 0")
            
            # Check for infinite values
            inf_count = np.isinf(self.df[col]).sum()
            if inf_count > 0:
                self.df = self.df[~np.isinf(self.df[col])]
                validation_issues += inf_count
                print(f"   {col}: Removed {inf_count} infinite values")
        
        if validation_issues == 0:
            print("   ✅ No validation issues found!")
        else:
            print(f"\n   ✅ Financial column validation complete")
            print(f"   Total validation issues corrected: {validation_issues}")
        
        return self.df
    
    def run_cleaning_pipeline(self, remove_duplicates=True, handle_missing=True, 
                             handle_outliers=True, validate_financial=True,
                             outlier_method='cap', outlier_factor=1.5):
        """Execute the complete data cleaning pipeline."""
        print("\n" + "=" * 60)
        print("🔧 STARTING DATA CLEANING PIPELINE")
        print("=" * 60)
        print(f"   Initial Shape: {self.cleaning_log['initial_shape']}")
        
        if remove_duplicates:
            self.remove_duplicates()
        
        if handle_missing:
            self.handle_missing_values(strategy='smart')
        
        if handle_outliers:
            self.handle_outliers(method=outlier_method, factor=outlier_factor)
        
        if validate_financial:
            self.validate_financial_columns()
        
        self.cleaning_log['final_shape'] = self.df.shape
        self.cleaning_log['records_removed'] = self.cleaning_log['initial_shape'][0] - self.df.shape[0]
        
        print("\n" + "=" * 60)
        print("✅ DATA CLEANING COMPLETE")
        print("=" * 60)
        print(f"   Final Shape: {self.cleaning_log['final_shape']}")
        print(f"   Total Records Removed: {self.cleaning_log['records_removed']}")
        
        return self.df, self.cleaning_log


# Execute the cleaning pipeline
cleaning_pipeline = DataCleaningPipeline(df_raw)
df_cleaned, cleaning_log = cleaning_pipeline.run_cleaning_pipeline(
    remove_duplicates=True,
    handle_missing=True,
    handle_outliers=True,
    validate_financial=True,
    outlier_method='cap',
    outlier_factor=1.5
)


# ================================================================================
# SECTION 4: FEATURE ENGINEERING
# ================================================================================

class FeatureEngineering:
    """
    A class to engineer financial ratio features from the dataset.
    """
    
    def __init__(self, df):
        """Initialize feature engineering with cleaned dataframe."""
        self.df = df.copy()
        self.features_created = []
    
    def create_ratio_features(self):
        """Create all ratio features as percentage of income."""
        print("\n" + "=" * 60)
        print("⚙️ FEATURE ENGINEERING: RATIO FEATURES")
        print("=" * 60)
        
        # Ensure income is not zero to avoid division errors
        if 'Monthly_Income' not in self.df.columns:
            print("   ⚠️ Warning: Monthly_Income column not found!")
            return self.df
            
        self.df['Monthly_Income'] = self.df['Monthly_Income'].replace(0, np.nan)
        self.df['Monthly_Income'] = self.df['Monthly_Income'].fillna(self.df['Monthly_Income'].median())
        
        # Define ratio calculations with explanations
        ratio_definitions = {
            'Savings_Ratio': {
                'numerator': 'Desired_Savings',
                'description': 'Percentage of income saved',
                'weight': 0.4
            },
            'Debt_Ratio': {
                'numerator': 'Loan_Repayment',
                'description': 'Percentage of income towards debt repayment',
                'weight': 0.3
            },
            'Disposable_Ratio': {
                'numerator': 'Disposable_Income',
                'description': 'Percentage of income available for discretionary spending',
                'weight': 0.3
            },
            'EatingOut_Ratio': {
                'numerator': 'Eating_Out',
                'description': 'Percentage of income spent on dining out',
                'weight': 0.4
            },
            'Entertainment_Ratio': {
                'numerator': 'Entertainment',
                'description': 'Percentage of income spent on entertainment',
                'weight': 0.3
            },
            'Misc_Ratio': {
                'numerator': 'Miscellaneous',
                'description': 'Percentage of income spent on miscellaneous items',
                'weight': 0.3
            },
            'Housing_Ratio': {
                'numerator': 'Housing_Expense',
                'description': 'Percentage of income spent on housing',
                'weight': 0.0
            },
            'Groceries_Ratio': {
                'numerator': 'Groceries',
                'description': 'Percentage of income spent on groceries',
                'weight': 0.0
            },
            'Transport_Ratio': {
                'numerator': 'Transport',
                'description': 'Percentage of income spent on transport',
                'weight': 0.0
            },
            'Utilities_Ratio': {
                'numerator': 'Utilities',
                'description': 'Percentage of income spent on utilities',
                'weight': 0.0
            }
        }
        
        # Create each ratio feature
        print("\n   Creating Ratio Features:")
        print("   " + "-" * 50)
        
        for feature_name, config in ratio_definitions.items():
            numerator_col = config['numerator']
            
            if numerator_col not in self.df.columns:
                print(f"\n   ⏭️ Skipped {feature_name} (column not found)")
                continue
            
            # Calculate ratio as percentage
            self.df[feature_name] = (self.df[numerator_col] / self.df['Monthly_Income']) * 100
            
            # Clip to reasonable range (0-200%)
            self.df[feature_name] = self.df[feature_name].clip(0, 200)
            
            # Store metadata
            self.features_created.append({
                'feature': feature_name,
                'source': numerator_col,
                'description': config['description']
            })
            
            # Print statistics
            stats = self.df[feature_name].describe()
            print(f"\n   📊 {feature_name}")
            print(f"      Source: {numerator_col} / Monthly_Income * 100")
            print(f"      Mean: {stats['mean']:.2f}%")
            print(f"      Std: {stats['std']:.2f}%")
            print(f"      Range: [{stats['min']:.2f}%, {stats['max']:.2f}%]")
        
        return self.df
    
    def create_additional_features(self):
        """Create additional derived features for comprehensive analysis."""
        print("\n" + "=" * 60)
        print("⚙️ FEATURE ENGINEERING: ADDITIONAL FEATURES")
        print("=" * 60)
        
        # Total essential expenses
        essential_cols = ['Housing_Expense', 'Utilities', 'Transport', 
                         'Healthcare', 'Loan_Repayment', 'Insurance']
        available_essential = [c for c in essential_cols if c in self.df.columns]
        
        if available_essential:
            self.df['Total_Essential_Expenses'] = self.df[available_essential].sum(axis=1)
            self.df['Essential_Expense_Ratio'] = (self.df['Total_Essential_Expenses'] / 
                                                  self.df['Monthly_Income']) * 100
            print("   ✅ Created: Total_Essential_Expenses, Essential_Expense_Ratio")
        
        # Discretionary expenses
        discretionary_cols = ['Eating_Out', 'Entertainment', 'Shopping' if 'Shopping' in self.df.columns else None, 'Miscellaneous']
        discretionary_cols = [c for c in discretionary_cols if c and c in self.df.columns]
        
        if discretionary_cols:
            self.df['Total_Discretionary_Expenses'] = self.df[discretionary_cols].sum(axis=1)
            self.df['Discretionary_Expense_Ratio'] = (self.df['Total_Discretionary_Expenses'] / 
                                                       self.df['Monthly_Income']) * 100
            print("   ✅ Created: Total_Discretionary_Expenses, Discretionary_Expense_Ratio")
        
        # Total expenses
        expense_cols = ['Housing_Expense', 'Loan_Repayment', 'Insurance', 'Groceries',
                       'Transport', 'Eating_Out', 'Entertainment', 'Utilities', 
                       'Healthcare', 'Education', 'Miscellaneous']
        available_expenses = [c for c in expense_cols if c in self.df.columns]
        
        if available_expenses:
            self.df['Total_Monthly_Expenses'] = self.df[available_expenses].sum(axis=1)
            self.df['Expense_Coverage_Ratio'] = (self.df['Total_Monthly_Expenses'] / 
                                                 self.df['Monthly_Income']) * 100
            print("   ✅ Created: Total_Monthly_Expenses, Expense_Coverage_Ratio")
        
        # Savings behavior features
        if 'Desired_Savings' in self.df.columns and 'Loan_Repayment' in self.df.columns:
            self.df['Savings_Coverage_Ratio'] = self.df['Desired_Savings'] / (
                self.df['Loan_Repayment'] + 1)
            print("   ✅ Created: Savings_Coverage_Ratio")
        
        # Debt burden indicator
        if 'Debt_Ratio' in self.df.columns:
            self.df['Debt_Burden_Indicator'] = np.where(
                self.df['Debt_Ratio'] > 30, 'High',
                np.where(self.df['Debt_Ratio'] > 15, 'Medium', 'Low')
            )
            print("   ✅ Created: Debt_Burden_Indicator")
        
        # Emergency fund proxy (based on savings ratio)
        if 'Savings_Ratio' in self.df.columns:
            self.df['Emergency_Fund_Status'] = np.where(
                self.df['Savings_Ratio'] > 20, 'Good',
                np.where(self.df['Savings_Ratio'] > 10, 'Adequate', 'Insufficient')
            )
            print("   ✅ Created: Emergency_Fund_Status")
        
        # Spending balance indicator
        if 'Essential_Expense_Ratio' in self.df.columns and 'Discretionary_Expense_Ratio' in self.df.columns:
            self.df['Spending_Balance'] = self.df['Essential_Expense_Ratio'] - self.df['Discretionary_Expense_Ratio']
            print("   ✅ Created: Spending_Balance")
        
        return self.df
    
    def get_feature_summary(self):
        """Generate a summary of all engineered features."""
        print("\n" + "=" * 60)
        print("📋 ENGINEERED FEATURE SUMMARY")
        print("=" * 60)
        
        ratio_features = ['Savings_Ratio', 'Debt_Ratio', 'Disposable_Ratio',
                         'EatingOut_Ratio', 'Entertainment_Ratio', 'Misc_Ratio',
                         'Housing_Ratio', 'Groceries_Ratio', 'Transport_Ratio', 'Utilities_Ratio']
        
        summary_df = pd.DataFrame()
        for feat in ratio_features:
            if feat in self.df.columns:
                summary_df[feat] = self.df[feat].describe()
        
        print(summary_df.round(2).to_string())
        
        return summary_df


# Initialize and run feature engineering
feature_eng = FeatureEngineering(df_cleaned)
df_featured = feature_eng.create_ratio_features()
df_featured = feature_eng.create_additional_features()
feature_summary = feature_eng.get_feature_summary()


# ================================================================================
# SECTION 5: NOVEL FINANCIAL METRICS DEVELOPMENT
# ================================================================================

class FinancialMetricsCalculator:
    """
    Calculate novel financial wellness metrics for the Financial Twin system.
    """
    
    def __init__(self, df):
        """Initialize with the feature-engineered dataframe."""
        self.df = df.copy()
        self.metrics = {}
    
    def calculate_financial_resilience_score(self):
        """Calculate the Financial Resilience Score (FRS)."""
        print("\n" + "=" * 60)
        print("🎯 CALCULATING FINANCIAL RESILIENCE SCORE (FRS)")
        print("=" * 60)
        print("\n   Formula: FRS = 0.4 × Savings_Ratio + 0.3 × Disposable_Ratio + 0.3 × (100 − Debt_Ratio)")
        
        # Calculate FRS using the weighted formula
        frs = (
            0.4 * self.df['Savings_Ratio'] +
            0.3 * self.df['Disposable_Ratio'] +
            0.3 * (100 - self.df['Debt_Ratio'])
        )
        
        # Clip to valid range [0, 100]
        self.df['Financial_Resilience_Score'] = frs.clip(0, 100)
        
        # Store statistics
        self.metrics['FRS'] = {
            'mean': self.df['Financial_Resilience_Score'].mean(),
            'std': self.df['Financial_Resilience_Score'].std(),
            'min': self.df['Financial_Resilience_Score'].min(),
            'max': self.df['Financial_Resilience_Score'].max(),
            'median': self.df['Financial_Resilience_Score'].median()
        }
        
        # Print detailed statistics
        print("\n   📊 FRS Statistics:")
        print(f"      Mean:   {self.metrics['FRS']['mean']:.2f}")
        print(f"      Std:    {self.metrics['FRS']['std']:.2f}")
        print(f"      Min:    {self.metrics['FRS']['min']:.2f}")
        print(f"      Max:    {self.metrics['FRS']['max']:.2f}")
        print(f"      Median: {self.metrics['FRS']['median']:.2f}")
        
        # Distribution analysis
        high_resilience = (self.df['Financial_Resilience_Score'] >= 75).sum()
        medium_resilience = ((self.df['Financial_Resilience_Score'] >= 50) & 
                            (self.df['Financial_Resilience_Score'] < 75)).sum()
        low_resilience = (self.df['Financial_Resilience_Score'] < 50).sum()
        
        print("\n   📈 Distribution:")
        print(f"      High Resilience (≥75):   {high_resilience:,} ({high_resilience/len(self.df)*100:.1f}%)")
        print(f"      Medium Resilience (50-75): {medium_resilience:,} ({medium_resilience/len(self.df)*100:.1f}%)")
        print(f"      Low Resilience (<50):    {low_resilience:,} ({low_resilience/len(self.df)*100:.1f}%)")
        
        return self.df['Financial_Resilience_Score']
    
    def calculate_wealth_leakage_index(self):
        """Calculate the Wealth Leakage Index (WLI)."""
        print("\n" + "=" * 60)
        print("💧 CALCULATING WEALTH LEAKAGE INDEX (WLI)")
        print("=" * 60)
        print("\n   Formula: WLI = 0.4 × EatingOut_Ratio + 0.3 × Entertainment_Ratio + 0.3 × Misc_Ratio")
        
        # Calculate WLI using the weighted formula
        wli = (
            0.4 * self.df['EatingOut_Ratio'] +
            0.3 * self.df['Entertainment_Ratio'] +
            0.3 * self.df['Misc_Ratio']
        )
        
        # Clip to valid range [0, 100]
        self.df['Wealth_Leakage_Index'] = wli.clip(0, 100)
        
        # Store statistics
        self.metrics['WLI'] = {
            'mean': self.df['Wealth_Leakage_Index'].mean(),
            'std': self.df['Wealth_Leakage_Index'].std(),
            'min': self.df['Wealth_Leakage_Index'].min(),
            'max': self.df['Wealth_Leakage_Index'].max(),
            'median': self.df['Wealth_Leakage_Index'].median()
        }
        
        # Print detailed statistics
        print("\n   📊 WLI Statistics:")
        print(f"      Mean:   {self.metrics['WLI']['mean']:.2f}")
        print(f"      Std:    {self.metrics['WLI']['std']:.2f}")
        print(f"      Min:    {self.metrics['WLI']['min']:.2f}")
        print(f"      Max:    {self.metrics['WLI']['max']:.2f}")
        print(f"      Median: {self.metrics['WLI']['median']:.2f}")
        
        # Distribution analysis
        minimal_leakage = (self.df['Wealth_Leakage_Index'] < 15).sum()
        moderate_leakage = ((self.df['Wealth_Leakage_Index'] >= 15) & 
                           (self.df['Wealth_Leakage_Index'] < 30)).sum()
        high_leakage = (self.df['Wealth_Leakage_Index'] >= 30).sum()
        
        print("\n   📈 Distribution:")
        print(f"      Minimal Leakage (<15):  {minimal_leakage:,} ({minimal_leakage/len(self.df)*100:.1f}%)")
        print(f"      Moderate Leakage (15-30): {moderate_leakage:,} ({moderate_leakage/len(self.df)*100:.1f}%)")
        print(f"      High Leakage (≥30):     {high_leakage:,} ({high_leakage/len(self.df)*100:.1f}%)")
        
        return self.df['Wealth_Leakage_Index']
    
    def calculate_financial_burnout_score(self):
        """Calculate the Financial Burnout Score (FBS)."""
        print("\n" + "=" * 60)
        print("🔥 CALCULATING FINANCIAL BURNOUT SCORE (FBS)")
        print("=" * 60)
        print("\n   Formula: FBS = 0.35×DebtPressure + 0.35×LowSavings + 0.15×DependentsFactor + 0.15×LowDisposableIncome")
        
        # Calculate component scores
        debt_pressure = self.df['Debt_Ratio'].clip(0, 100)
        low_savings = (100 - self.df['Savings_Ratio'].clip(0, 100))
        
        # Dependents Factor: Scale based on number of dependents
        dependents_factor = np.where(
            self.df['Dependents'] <= 2, 
            self.df['Dependents'] * 15,
            np.where(self.df['Dependents'] <= 4, 
                     30 + (self.df['Dependents'] - 2) * 20,
                     70 + (self.df['Dependents'] - 4) * 10)
        ).clip(0, 100)
        
        low_disposable = (100 - self.df['Disposable_Ratio'].clip(0, 100))
        
        # Calculate weighted FBS
        fbs = (
            0.35 * debt_pressure +
            0.35 * low_savings +
            0.15 * dependents_factor +
            0.15 * low_disposable
        )
        
        # Clip to valid range [0, 100]
        self.df['Financial_Burnout_Score'] = fbs.clip(0, 100)
        
        # Store component scores
        self.df['Component_DebtPressure'] = debt_pressure
        self.df['Component_LowSavings'] = low_savings
        self.df['Component_DependentsFactor'] = dependents_factor
        self.df['Component_LowDisposableIncome'] = low_disposable
        
        # Store statistics
        self.metrics['FBS'] = {
            'mean': self.df['Financial_Burnout_Score'].mean(),
            'std': self.df['Financial_Burnout_Score'].std(),
            'min': self.df['Financial_Burnout_Score'].min(),
            'max': self.df['Financial_Burnout_Score'].max(),
            'median': self.df['Financial_Burnout_Score'].median()
        }
        
        # Print detailed statistics
        print("\n   📊 FBS Statistics:")
        print(f"      Mean:   {self.metrics['FBS']['mean']:.2f}")
        print(f"      Std:    {self.metrics['FBS']['std']:.2f}")
        print(f"      Min:    {self.metrics['FBS']['min']:.2f}")
        print(f"      Max:    {self.metrics['FBS']['max']:.2f}")
        print(f"      Median: {self.metrics['FBS']['median']:.2f}")
        
        # Distribution analysis
        low_burnout = (self.df['Financial_Burnout_Score'] < 30).sum()
        medium_burnout = ((self.df['Financial_Burnout_Score'] >= 30) & 
                         (self.df['Financial_Burnout_Score'] < 50)).sum()
        high_burnout = (self.df['Financial_Burnout_Score'] >= 50).sum()
        
        print("\n   📈 Distribution:")
        print(f"      Low Burnout (<30):      {low_burnout:,} ({low_burnout/len(self.df)*100:.1f}%)")
        print(f"      Medium Burnout (30-50): {medium_burnout:,} ({medium_burnout/len(self.df)*100:.1f}%)")
        print(f"      High Burnout (≥50):     {high_burnout:,} ({high_burnout/len(self.df)*100:.1f}%)")
        
        return self.df['Financial_Burnout_Score']
    
    def calculate_all_metrics(self):
        """Calculate all novel financial metrics."""
        print("\n" + "=" * 60)
        print("🚀 CALCULATING ALL NOVEL FINANCIAL METRICS")
        print("=" * 60)
        
        self.calculate_financial_resilience_score()
        self.calculate_wealth_leakage_index()
        self.calculate_financial_burnout_score()
        
        print("\n" + "=" * 60)
        print("📋 METRICS SUMMARY")
        print("=" * 60)
        
        metrics_summary = pd.DataFrame(self.metrics).T
        print(metrics_summary.round(2).to_string())
        
        return self.df
    
    def get_metrics_correlation(self):
        """Calculate correlation between novel metrics."""
        metrics_cols = ['Financial_Resilience_Score', 'Wealth_Leakage_Index', 
                        'Financial_Burnout_Score']
        
        correlation = self.df[metrics_cols].corr()
        return correlation


# Initialize and calculate all metrics
metrics_calc = FinancialMetricsCalculator(df_featured)
df_metrics = metrics_calc.calculate_all_metrics()

metrics_correlation = metrics_calc.get_metrics_correlation()
print("\n📊 Correlation Between Novel Metrics:")
print(metrics_correlation.round(3).to_string())


# ================================================================================
# SECTION 6: RISK LEVEL CLASSIFICATION
# ================================================================================

class RiskClassifier:
    """Classify households into risk levels based on Financial Resilience Score."""
    
    def __init__(self, df):
        """Initialize with dataframe containing FRS."""
        self.df = df.copy()
    
    def assign_risk_levels(self):
        """Assign risk levels based on Financial Resilience Score thresholds."""
        print("\n" + "=" * 60)
        print("⚠️ RISK LEVEL CLASSIFICATION")
        print("=" * 60)
        print("\n   Thresholds:")
        print("      FRS ≥ 75 → Low Risk (🟢)")
        print("      50 ≤ FRS < 75 → Medium Risk (🟡)")
        print("      FRS < 50 → High Risk (🔴)")
        
        # Assign risk levels using conditional logic
        self.df['Risk_Level'] = np.where(
            self.df['Financial_Resilience_Score'] >= 75,
            'Low Risk',
            np.where(
                self.df['Financial_Resilience_Score'] >= 50,
                'Medium Risk',
                'High Risk'
            )
        )
        
        # Create risk level encoding
        self.df['Risk_Level_Encoded'] = self.df['Risk_Level'].map({
            'Low Risk': 0,
            'Medium Risk': 1,
            'High Risk': 2
        })
        
        # Create risk score
        self.df['Risk_Score'] = 100 - self.df['Financial_Resilience_Score']
        
        # Print distribution
        print("\n   📊 Risk Level Distribution:")
        print("   " + "-" * 40)
        
        risk_counts = self.df['Risk_Level'].value_counts()
        for level in ['Low Risk', 'Medium Risk', 'High Risk']:
            count = risk_counts.get(level, 0)
            pct = count / len(self.df) * 100
            icon = '🟢' if level == 'Low Risk' else ('🟡' if level == 'Medium Risk' else '🔴')
            print(f"      {icon} {level}: {count:,} ({pct:.1f}%)")
        
        return self.df
    
    def create_risk_profile(self):
        """Create detailed risk profiles for each risk level."""
        print("\n" + "=" * 60)
        print("📋 DETAILED RISK PROFILES")
        print("=" * 60)
        
        profile_metrics = ['Financial_Resilience_Score', 'Wealth_Leakage_Index', 
                          'Financial_Burnout_Score', 'Savings_Ratio', 'Debt_Ratio',
                          'Disposable_Ratio', 'Monthly_Income']
        
        risk_means = self.df.groupby('Risk_Level')[profile_metrics].mean().round(2)
        
        print("\n   Mean values by Risk Level:")
        print(risk_means.to_string())
        
        return risk_means
    
    def generate_recommendations(self):
        """Generate personalized recommendations based on risk level."""
        recommendations = {
            'Low Risk': {
                'status': '✅ Healthy Financial Status',
                'priority_actions': 'Long-term wealth building',
                'recommendations': [
                    'Maintain current savings discipline',
                    'Consider increasing retirement contributions',
                    'Explore investment diversification opportunities',
                    'Build emergency fund to 6+ months expenses'
                ]
            },
            'Medium Risk': {
                'status': '⚠️ Moderate Financial Vulnerability',
                'priority_actions': 'Debt management and savings acceleration',
                'recommendations': [
                    'Review and reduce discretionary spending',
                    'Accelerate debt repayment strategy',
                    'Increase emergency fund contributions',
                    'Consider refinancing high-interest loans'
                ]
            },
            'High Risk': {
                'status': '🚨 Critical Financial Attention Required',
                'priority_actions': 'Urgent debt reduction and expense control',
                'recommendations': [
                    'Immediate review of all expenses',
                    'Prioritize essential needs over wants',
                    'Create and stick to strict budget',
                    'Seek debt counseling services',
                    'Consider income enhancement options'
                ]
            }
        }
        
        print("\n" + "=" * 60)
        print("💡 RECOMMENDATIONS BY RISK LEVEL")
        print("=" * 60)
        
        for level, info in recommendations.items():
            print(f"\n   {info['status']}")
            print(f"   Priority Actions: {info['priority_actions']}")
            print("   Recommendations:")
            for rec in info['recommendations']:
                print(f"      • {rec}")
        
        return recommendations


# Initialize and run risk classification
risk_classifier = RiskClassifier(df_metrics)
df_risk = risk_classifier.assign_risk_levels()
risk_profiles = risk_classifier.create_risk_profile()
recommendations = risk_classifier.generate_recommendations()

# Add recommendations to dataframe
recommendation_map = {
    'Low Risk': 'Maintain savings discipline and explore investments',
    'Medium Risk': 'Focus on debt reduction and expense control',
    'High Risk': 'Urgent: Create strict budget and reduce expenses'
}
df_risk['Recommendation'] = df_risk['Risk_Level'].map(recommendation_map)

print("\n" + "=" * 60)
print(f"✅ Risk Classification Complete!")
print(f"   Total Records: {len(df_risk):,}")
print(f"   Columns: {df_risk.shape[1]}")
print("=" * 60)


# ================================================================================
# SECTION 7: VISUALIZATION & ANALYSIS
# ================================================================================

class FinancialVisualization:
    """Create visualizations for financial wellness metrics."""
    
    def __init__(self, df, save_path='visualizations'):
        """Initialize visualization class."""
        self.df = df
        self.save_path = save_path
        
        self.colors = {
            'frs': '#2E86AB',
            'wli': '#E94F37',
            'fbs': '#F39237',
            'low_risk': '#28A745',
            'medium_risk': '#FFC107',
            'high_risk': '#DC3545'
        }
        
        os.makedirs(save_path, exist_ok=True)
    
    def plot_distribution(self, column, title, xlabel, color, filename):
        """Plot distribution with histogram and KDE."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(self.df[column], bins=50, color=color, alpha=0.7, edgecolor='black')
        axes[0].axvline(self.df[column].mean(), color='red', linestyle='--', 
                       label=f'Mean: {self.df[column].mean():.2f}')
        axes[0].axvline(self.df[column].median(), color='green', linestyle='--', 
                       label=f'Median: {self.df[column].median():.2f}')
        axes[0].set_xlabel(xlabel)
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'{title} - Distribution Histogram')
        axes[0].legend()
        
        self.df[column].plot(kind='kde', ax=axes[1], color=color, linewidth=2)
        axes[1].fill_between(axes[1].get_lines()[0].get_xdata(), 
                             axes[1].get_lines()[0].get_ydata(), 
                             alpha=0.3, color=color)
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel('Density')
        axes[1].set_title(f'{title} - Kernel Density Estimation')
        
        stats_text = f'Mean: {self.df[column].mean():.2f}\n'
        stats_text += f'Std: {self.df[column].std():.2f}\n'
        stats_text += f'Min: {self.df[column].min():.2f}\n'
        stats_text += f'Max: {self.df[column].max():.2f}'
        
        axes[1].text(0.95, 0.95, stats_text, transform=axes[1].transAxes, 
                     verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f'{self.save_path}/{filename}', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def plot_frs_distribution(self):
        print("\n" + "=" * 60)
        print("📊 VISUALIZATION: Financial Resilience Score Distribution")
        print("=" * 60)
        return self.plot_distribution('Financial_Resilience_Score', 'Financial Resilience Score (FRS)',
                                      'FRS Value (0-100)', self.colors['frs'], 'frs_distribution.png')
    
    def plot_wli_distribution(self):
        print("\n" + "=" * 60)
        print("📊 VISUALIZATION: Wealth Leakage Index Distribution")
        print("=" * 60)
        return self.plot_distribution('Wealth_Leakage_Index', 'Wealth Leakage Index (WLI)',
                                      'WLI Value (0-100)', self.colors['wli'], 'wli_distribution.png')
    
    def plot_fbs_distribution(self):
        print("\n" + "=" * 60)
        print("📊 VISUALIZATION: Financial Burnout Score Distribution")
        print("=" * 60)
        return self.plot_distribution('Financial_Burnout_Score', 'Financial Burnout Score (FBS)',
                                      'FBS Value (0-100)', self.colors['fbs'], 'fbs_distribution.png')
    
    def plot_correlation_heatmap(self):
        print("\n" + "=" * 60)
        print("📊 VISUALIZATION: Correlation Heatmap")
        print("=" * 60)
        
        correlation_cols = ['Monthly_Income', 'Savings_Ratio', 'Debt_Ratio', 'Disposable_Ratio',
                           'EatingOut_Ratio', 'Entertainment_Ratio', 'Misc_Ratio',
                           'Financial_Resilience_Score', 'Wealth_Leakage_Index', 
                           'Financial_Burnout_Score', 'Risk_Score']
        
        correlation_cols = [c for c in correlation_cols if c in self.df.columns]
        corr_matrix = self.df[correlation_cols].corr()
        
        fig, ax = plt.subplots(figsize=(14, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                    cmap='RdYlBu_r', center=0, vmin=-1, vmax=1,
                    square=True, linewidths=0.5, ax=ax,
                    cbar_kws={'shrink': 0.8, 'label': 'Correlation Coefficient'})
        
        ax.set_title('Financial Metrics Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_path}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig, corr_matrix
    
    def plot_risk_level_distribution(self):
        print("\n" + "=" * 60)
        print("📊 VISUALIZATION: Risk Level Distribution")
        print("=" * 60)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        risk_order = ['Low Risk', 'Medium Risk', 'High Risk']
        colors_list = [self.colors['low_risk'], self.colors['medium_risk'], self.colors['high_risk']]
        
        ax1 = axes[0]
        risk_counts = self.df['Risk_Level'].value_counts().reindex(risk_order).fillna(0)
        bars = ax1.bar(risk_order, risk_counts.values, color=colors_list, edgecolor='black', linewidth=1.5)
        
        for bar, count in zip(bars, risk_counts.values):
            height = bar.get_height()
            ax1.annotate(f'{int(count):,}\n({count/len(self.df)*100:.1f}%)',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax1.set_xlabel('Risk Level', fontsize=12)
        ax1.set_ylabel('Number of Households', fontsize=12)
        ax1.set_title('Risk Level Distribution', fontsize=14, fontweight='bold')
        
        max_val = max(risk_counts.values) if len(risk_counts.values) > 0 and risk_counts.values.max() > 0 else 1
        ax1.set_ylim(0, max_val * 1.15)
        
        ax2 = axes[1]
        nonzero_indices = risk_counts > 0
        if nonzero_indices.any():
            nonzero_labels = [risk_order[i] for i in range(len(risk_order)) if nonzero_indices.iloc[i]]
            nonzero_values = [risk_counts.iloc[i] for i in range(len(risk_counts)) if nonzero_indices.iloc[i]]
            nonzero_colors = [colors_list[i] for i in range(len(colors_list)) if nonzero_indices.iloc[i]]
            
            wedges, texts, autotexts = ax2.pie(nonzero_values, labels=nonzero_labels, 
                                                colors=nonzero_colors, autopct='%1.1f%%',
                                                explode=[0.02] * len(nonzero_values),
                                                shadow=True, startangle=90)
            
            for autotext in autotexts:
                autotext.set_fontsize(11)
                autotext.set_fontweight('bold')
        else:
            ax2.text(0.5, 0.5, 'No Data', ha='center', va='center')
        
        ax2.set_title('Risk Level Proportions', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.save_path}/risk_level_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def plot_metrics_comparison(self):
        print("\n" + "=" * 60)
        print("📊 VISUALIZATION: Novel Metrics Comparison")
        print("=" * 60)
        
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        metrics = [
            ('Financial_Resilience_Score', 'FRS', self.colors['frs']),
            ('Wealth_Leakage_Index', 'WLI', self.colors['wli']),
            ('Financial_Burnout_Score', 'FBS', self.colors['fbs'])
        ]
        
        for ax, (col, name, color) in zip(axes, metrics):
            bp = ax.boxplot(self.df[col], patch_artist=True)
            
            for patch in bp['boxes']:
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            for median in bp['medians']:
                median.set_color('black')
                median.set_linewidth(2)
            
            ax.set_title(f'{name} Box Plot', fontsize=12, fontweight='bold')
            ax.set_ylabel('Score Value')
            ax.grid(True, alpha=0.3)
            
            mean_val = self.df[col].mean()
            ax.scatter([1], [mean_val], color='red', s=100, zorder=5, marker='D', label='Mean')
            ax.legend()
        
        plt.suptitle('Novel Financial Metrics Distribution Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_path}/metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def plot_all_visualizations(self):
        print("\n" + "=" * 60)
        print("🚀 GENERATING ALL VISUALIZATIONS")
        print("=" * 60)
        
        self.plot_frs_distribution()
        self.plot_wli_distribution()
        self.plot_fbs_distribution()
        self.plot_correlation_heatmap()
        self.plot_risk_level_distribution()
        self.plot_metrics_comparison()
        
        print("\n" + "=" * 60)
        print("✅ ALL VISUALIZATIONS GENERATED")
        print(f"   Saved to: {self.save_path}/")
        print("=" * 60)


# Initialize and generate visualizations
viz = FinancialVisualization(df_risk, save_path='visualizations')
viz.plot_all_visualizations()


# ================================================================================
# SECTION 8: EXPORT PROCESSED DATASET
# ================================================================================

def export_processed_dataset(df, output_path='FinancialTwin_Processed.csv'):
    """Export the processed dataset to CSV format."""
    print("\n" + "=" * 60)
    print("💾 EXPORTING PROCESSED DATASET")
    print("=" * 60)
    
    # Select columns for export
    column_order = [
        # Original columns
        'Age', 'Dependents', 'Occupation', 'City_Tier', 'Monthly_Income',
        'Housing_Expense', 'Loan_Repayment', 'Insurance', 'Groceries',
        'Transport', 'Eating_Out', 'Entertainment', 'Utilities',
        'Healthcare', 'Education', 'Miscellaneous', 'Desired_Savings_Percentage',
        'Desired_Savings', 'Disposable_Income',
        # Potential savings columns
        'Potential_Savings_Groceries', 'Potential_Savings_Transport',
        'Potential_Savings_Eating_Out', 'Potential_Savings_Entertainment',
        'Potential_Savings_Utilities', 'Potential_Savings_Healthcare',
        'Potential_Savings_Education', 'Potential_Savings_Miscellaneous',
        # Engineered Ratio Features
        'Savings_Ratio', 'Debt_Ratio', 'Disposable_Ratio',
        'EatingOut_Ratio', 'Entertainment_Ratio', 'Misc_Ratio',
        'Housing_Ratio', 'Groceries_Ratio', 'Transport_Ratio', 'Utilities_Ratio',
        'Total_Essential_Expenses', 'Total_Discretionary_Expenses', 'Total_Monthly_Expenses',
        'Essential_Expense_Ratio', 'Discretionary_Expense_Ratio', 'Expense_Coverage_Ratio',
        'Savings_Coverage_Ratio', 'Spending_Balance',
        # Categorical Indicators
        'Debt_Burden_Indicator', 'Emergency_Fund_Status',
        # Novel Financial Metrics
        'Financial_Resilience_Score', 'Wealth_Leakage_Index', 'Financial_Burnout_Score',
        # Component Scores
        'Component_DebtPressure', 'Component_LowSavings', 
        'Component_DependentsFactor', 'Component_LowDisposableIncome',
        # Risk Classification
        'Risk_Level', 'Risk_Level_Encoded', 'Risk_Score', 'Recommendation'
    ]
    
    export_columns = [c for c in column_order if c in df.columns]
    df_export = df[export_columns].copy()
    df_export.to_csv(output_path, index=False)
    
    print(f"   ✅ Dataset exported successfully!")
    print(f"   Path: {output_path}")
    print(f"   Records: {len(df_export):,}")
    print(f"   Columns: {len(df_export.columns)}")
    print(f"   File size: {os.path.getsize(output_path) / 1024:.2f} KB")
    
    return df_export


# Export the processed dataset
df_final = export_processed_dataset(df_risk, output_path='FinancialTwin_Processed.csv')


# ================================================================================
# SECTION 9: SUMMARY & CONCLUSIONS
# ================================================================================

def generate_pipeline_summary(df):
    """Generate a comprehensive summary of the entire pipeline."""
    print("\n" + "=" * 70)
    print("📊 PIPELINE EXECUTION SUMMARY: AI FINANCIAL GUARDIAN & MENTOR")
    print("=" * 70)
    print(f"\n   📐 DATA DIMENSIONS")
    print(f"   Initial Records:    {cleaning_log['initial_shape'][0]:,}")
    print(f"   Final Records:      {len(df):,}")
    print(f"   Records Processed:  {cleaning_log['initial_shape'][0] - len(df):,}")
    print(f"   Total Features:     {len(df.columns)}")
    
    print(f"\n   🧹 DATA CLEANING")
    print(f"   Duplicates Removed:    {cleaning_log['duplicates_removed']}")
    print(f"   Missing Values:        Handled (Smart Strategy)")
    print(f"   Outliers:              Capped (IQR Method, Factor=1.5)")
    print(f"   Financial Validation:  Completed")
    
    print(f"\n   🎯 NOVEL FINANCIAL METRICS")
    print(f"   Financial Resilience Score (FRS):")
    print(f"      Mean: {df['Financial_Resilience_Score'].mean():.2f}")
    print(f"      Range: [{df['Financial_Resilience_Score'].min():.2f}, {df['Financial_Resilience_Score'].max():.2f}]")
    
    print(f"\n   Wealth Leakage Index (WLI):")
    print(f"      Mean: {df['Wealth_Leakage_Index'].mean():.2f}")
    print(f"      Range: [{df['Wealth_Leakage_Index'].min():.2f}, {df['Wealth_Leakage_Index'].max():.2f}]")
    
    print(f"\n   Financial Burnout Score (FBS):")
    print(f"      Mean: {df['Financial_Burnout_Score'].mean():.2f}")
    print(f"      Range: [{df['Financial_Burnout_Score'].min():.2f}, {df['Financial_Burnout_Score'].max():.2f}]")
    
    print(f"\n   ⚠️ RISK CLASSIFICATION")
    risk_counts = df['Risk_Level'].value_counts()
    for level in ['Low Risk', 'Medium Risk', 'High Risk']:
        count = risk_counts.get(level, 0)
        pct = count / len(df) * 100
        print(f"   {level}: {count:,} ({pct:.1f}%)")
    
    print("\n" + "=" * 70)
    print("✅ PIPELINE EXECUTION COMPLETE")
    print("=" * 70)
    print("\n   This processed dataset is now ready for:")
    print("   • Machine Learning Model Training")
    print("   • Financial Health Prediction")
    print("   • Personalized Recommendation Generation")
    print("   • Research Paper Publication")


# Generate final summary
pipeline_summary = generate_pipeline_summary(df_final)

# Display final dataset preview
print("\n📋 FINAL DATASET PREVIEW:")
print("=" * 70)
preview_cols = ['Monthly_Income', 'Savings_Ratio', 'Debt_Ratio',
                'Financial_Resilience_Score', 'Wealth_Leakage_Index', 
                'Financial_Burnout_Score', 'Risk_Level']
preview_cols = [c for c in preview_cols if c in df_final.columns]
print(df_final[preview_cols].head(10).to_string())

print("\n" + "=" * 70)
print("✅ ALL FEATURES DOCUMENTED")
print("=" * 70)


# ================================================================================
# END OF PIPELINE
# ================================================================================