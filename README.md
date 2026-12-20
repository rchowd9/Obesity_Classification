# Predicting Obesity Categories from Physiological and Lifestyle Features

**Author:** Riasat Chowdhury

## 1. Introduction

This project implements a complete machine learning pipeline for classifying individuals into seven weight categories using the Estimation of Obesity Levels dataset from the UCI Machine Learning Repository. The dataset contains demographic, eating-habit, and lifestyle attributes such as age, gender, height, weight, vegetable intake, physical activity, screen time, and mode of transportation.

The pipeline includes data cleaning and preprocessing, exploratory data analysis (EDA), model training and hyperparameter tuning, evaluation using multiple metrics, and interpretability techniques such as permutation feature importance and confusion-matrix error analysis. The goal is to identify the best-performing model and understand how much of the prediction comes from body measurements versus lifestyle habits.

## 2. Data Summary

- Total instances: 2,111 (2,087 after removing 24 duplicate rows)
- Total columns: 17 (16 predictors: 8 numeric and 8 categorical, plus 1 target)
- Target variable (`NObeyesdad`), seven classes:
  - Insufficient Weight
  - Normal Weight
  - Overweight Level I
  - Overweight Level II
  - Obesity Type I
  - Obesity Type II
  - Obesity Type III

The classes are fairly balanced, ranging from 12.9% to 16.6% of the data (272 to 351 rows each). There are no missing values. About 77% of the records are synthetic (generated with Weka's SMOTE filter) and 23% were collected through a web survey, so results are best read as a comparison of methods rather than an estimate for a real population.

## 3. Methodology

### Data Preprocessing

- Checked for missing values (none found) and removed 24 exact duplicate rows before splitting.
- Binary variables (Gender, family history, FAVC, SMOKE, SCC) were coded 0/1.
- CAEC and CALC were ordinal-encoded (no < Sometimes < Frequently < Always).
- MTRANS was one-hot encoded.
- The eight numeric features were Min-Max scaled to 0-1, fit on training data only.
- Outliers flagged by the IQR rule (168 Age values, 1 Height, 1 Weight) were kept because they are valid values and the tree-based models are robust to them.
- SMOTE was applied inside the training folds only, using an imbalanced-learn pipeline, so validation and test data were never touched.
- Data was split 80/20, stratified by the target (1,669 training rows, 418 test rows).

### Feature Sets

- **Full features:** all 16 predictors.
- **Lifestyle only:** 14 predictors, with Height and Weight removed, to measure how much habits predict weight status on their own.
- Calculated BMI was used only during EDA to check the labels and was excluded from modeling, because the labels are defined from BMI.

## 4. Models and Evaluation

### Models Implemented

Five supervised classification models were trained and evaluated:

- Decision Tree
- Random Forest
- Support Vector Machine (RBF kernel)
- XGBoost
- LightGBM

### Training and Tuning

- Baseline models were compared with 5-fold stratified cross-validation on the full and lifestyle-only feature sets.
- Random Forest was tuned with GridSearchCV (18 combinations, scored by macro F1).
- XGBoost and LightGBM were tuned with RandomizedSearchCV (12 draws from 108 combinations, scored by weighted F1).
- Decision Tree and SVM were used with default settings as baselines.
- All random seeds were set to 42. Final models were scored once on the held-out test set.

### Evaluation Metrics

- Accuracy
- Precision, Recall, and F1-Score (macro-averaged)
- Cohen's Kappa
- ROC-AUC (one-vs-rest)
- Confusion matrix

RMSE and R² were not used because they are regression metrics.

## 5. Results

Hold-out test performance (418 rows):

| Model | Accuracy | Precision | Recall | F1 | Kappa | ROC-AUC |
|---|---|---|---|---|---|---|
| **LightGBM (tuned)** | **0.9856** | **0.9851** | **0.9860** | **0.9854** | **0.9832** | **0.9996** |
| XGBoost (tuned) | 0.9737 | 0.9732 | 0.9744 | 0.9737 | 0.9693 | 0.9994 |
| Random Forest (tuned) | 0.9545 | 0.9547 | 0.9528 | 0.9531 | 0.9469 | 0.9963 |
| Decision Tree | 0.9402 | 0.9387 | 0.9393 | 0.9388 | 0.9301 | 0.9647 |
| SVM (RBF) | 0.8086 | 0.8055 | 0.8062 | 0.8046 | 0.7764 | 0.9666 |

- LightGBM misclassified only 6 of 418 test rows.
- Best settings: LightGBM used 300 trees, 15 leaves, and a learning rate of 0.05. XGBoost used 300 trees, depth 5, and a learning rate of 0.1. Random Forest used 200 trees, no depth limit, and a minimum split of 2.
- Without Height and Weight, cross-validated Random Forest accuracy dropped from 94.7% to 84.8%, showing that lifestyle habits carry real but limited signal.
- LightGBM was selected as the final model because it was best on every metric, its cross-validation scores agreed with its test scores, and no class had an F1 below 0.97.

## 6. Model Interpretability

- Permutation importance for LightGBM showed that Weight (about 0.77) and Height (about 0.31) dominate the predictions, followed by Gender (about 0.13). All other features were close to zero.
- Gender ranks third because Obesity Type II is entirely male and Type III entirely female in this dataset, which is likely an artifact of how the data was built.
- Random Forest Gini importance also ranked Weight, Height, Age, and FCVC highest.
- The confusion matrix shows that the few errors occur between neighboring BMI categories, where class boundaries overlap.

## 7. Discussion

The pipeline shows that body measurements nearly determine the weight category, which is expected because the labels are derived from BMI. The lifestyle-only result (about 85% accuracy) is the more realistic estimate of what habits alone can predict.

What did not work as well: the SVM underperformed at default settings, tuning Random Forest barely helped (macro F1 from 0.9457 to 0.9462), and most lifestyle features had near-zero importance.

Limitations: most records are synthetic, and because SMOTE interpolates between real rows, near-copies of the same underlying person can land in both the training and test sets, which may inflate scores. The test set is small, and the lifestyle-only comparison was run only on the baseline models.

## 8. Conclusion

This project built an end-to-end machine learning pipeline for obesity-level classification. Tuned LightGBM performed best, with 98.56% accuracy and a Cohen's kappa of 0.983, ahead of XGBoost, Random Forest, Decision Tree, and SVM.

Future work may include testing on real, non-synthetic survey data, trying boosting models on lifestyle-only features, comparing SMOTE with SMOTENC or no resampling, tuning the SVM, and exploring neural networks, wearable-device data, and a simple risk-screening dashboard.

## 9. How to Run

1. Install the requirements: `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm`, `matplotlib`, `seaborn`.
2. Download the dataset (link below) and place `ObesityDataSet_raw_and_data_sinthetic.csv` in the same folder as the notebook.
3. Open the notebook in Jupyter and run all cells from top to bottom.

## 10. Dataset Reference

Estimation of Obesity Levels Based on Eating Habits and Physical Condition

- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition
- DOI: https://doi.org/10.24432/C5H31Z
- Paper: Palechor, F. M., & de la Hoz Manotas, A. (2019). Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico. *Data in Brief, 25*, 104344. https://doi.org/10.1016/j.dib.2019.104344
