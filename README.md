# Credit Risk Modeling: Loan Default Prediction 🏦📊

## Overview
This project focuses on predicting the probability of a borrower defaulting on a loan. By analyzing demographic data, financial metrics, and credit history, this machine learning pipeline identifies high-risk borrowers. The project emphasizes strict data hygiene, advanced feature engineering, and class imbalance handling to deliver a model suitable for real-world financial decision-making.

## Key Features
* **Data Leakage Prevention:** Implemented a rigorous train/test split *prior* to any data imputation to ensure the model is evaluated on truly unseen data.
* **Financial Feature Engineering:** Created domain-specific features, including:
  * `interest_burden`: Estimates the absolute financial strain of the yearly interest.
  * `cred_hist_to_age`: Measures the proportion of a borrower's life spent building credit.
* **Class Imbalance Handling:** Utilized `class_weight='balanced'` configurations to prioritize the minority class (defaulters) and minimize costly false negatives.
* **Algorithm Comparison:** Contrasted an interpretable baseline model (**Logistic Regression**) with an advanced gradient boosting framework (**LightGBM**).
* **Business Insights:** Extracted and visualized feature importances to highlight the key drivers of loan defaults, providing a foundation for credit scorecard development.

## Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, LightGBM
* **Data Visualization:** Matplotlib, Seaborn

## Project Structure
* `credit_risk_dataset.csv`: The dataset containing financial and credit history records (ensure this is downloaded and placed in the root directory).
* `Credit_Risk_Modeling.ipynb`: The primary Jupyter Notebook containing the end-to-end pipeline, from data ingestion to model evaluation.

## Results
The project evaluates model performance using metrics tailored for imbalanced classification: **ROC AUC**, **Precision**, **Recall**, and **F1-Score**. LightGBM generally outperforms traditional Logistic Regression in handling non-linear relationships and capturing complex financial patterns, leading to higher recall for actual defaults.
