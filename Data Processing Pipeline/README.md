# 🛠️ Data Processing Pipeline — FinVisor AI

This folder contains the core data pipeline for **FinVisor AI: AI Financial Guardian & Mentor**.

For complete project documentation, architectural diagrams, metric formulas, and risk classification frameworks, please refer to the [Root README.md](../README.md).

---

## 📂 Folder Overview

- `ai_financial_guardian_real_data.py`: Main 1,400+ line Python script executing the full end-to-end pipeline.
- `config/settings.py`: Central configuration file managing paths, metric formula weights, IQR factors, and risk thresholds.
- `Dataset/`: Contains source datasets (`IndianSpendingHabits.csv`, `Personal_Finance_Dataset.csv`) and output cleaned data (`IndianSpendingHabits_cleaned.csv`).
- `data/interim/`: Stores intermediate datasets (`IndianSpendingHabits_features.csv`, `IndianSpendingHabits_metrics.csv`).
- `src/`: Modular Jupyter notebooks (`01_data_loading.ipynb` to `05_novel_metrics.ipynb`).
- `visualizations/`: Generated plots (`frs_distribution.png`, `wli_distribution.png`, `fbs_distribution.png`, `correlation_heatmap.png`, `risk_level_distribution.png`, `metrics_comparison.png`).
- `FinancialTwin_Processed.csv`: Final exported production dataset.

---

## 🚀 Execution Quickstart

To run the full end-to-end production script:

```bash
python ai_financial_guardian_real_data.py
```
