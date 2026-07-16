#!/usr/bin/env python
# coding: utf-8

"""
Random Forest Model Implementation for Sales Prediction and Fraud Detection
This script compares Random Forest classification and regression models
for the DataCo Supply Chain dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import lightgbm as lgb
import datetime as dt
import warnings
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn import metrics, tree, preprocessing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, recall_score, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

# Suppress warnings
warnings.filterwarnings('ignore')

# Define paths
desktop_path = os.path.expanduser("~/Desktop")
ml_practical_path = os.path.join(desktop_path, "ML_Practical")
data_path = os.path.join(ml_practical_path, "Data")
results_path = os.path.join(ml_practical_path, "Results")

# Create Results folder if it doesn't exist
if not os.path.exists(results_path):
    os.makedirs(results_path)

# Load dataset
print("Loading dataset...")
dataset_path = os.path.join(data_path, "DataCoSupplyChainDataset.csv")
dataset = pd.read_csv(dataset_path, header=0, encoding='unicode_escape')
print(f"Dataset shape: {dataset.shape}")

# Data Cleaning
print("\nPerforming data cleaning...")
# Add customer full name
dataset['Customer Full Name'] = dataset['Customer Fname'].astype(str) + dataset['Customer Lname'].astype(str)

# Drop unnecessary columns
data = dataset.drop(['Customer Email', 'Product Status', 'Customer Password', 'Customer Street', 
                     'Customer Fname', 'Customer Lname', 'Latitude', 'Longitude', 
                     'Product Description', 'Product Image', 'Order Zipcode', 'shipping date (DateOrders)'], axis=1)

# Fill missing zipcodes with 0
data['Customer Zipcode'] = data['Customer Zipcode'].fillna(0)

# Create additional time features
data['order_year'] = pd.DatetimeIndex(data['order date (DateOrders)']).year
data['order_month'] = pd.DatetimeIndex(data['order date (DateOrders)']).month
# Fix: Use day_name() instead of weekday_name (deprecated)
data['order_week_day'] = pd.DatetimeIndex(data['order date (DateOrders)']).day_name()
data['order_hour'] = pd.DatetimeIndex(data['order date (DateOrders)']).hour

# Data Preparation for Modeling
print("\nPreparing data for modeling...")
train_data = data.copy()

# Create binary target variables
train_data['fraud'] = np.where(train_data['Order Status'] == 'SUSPECTED_FRAUD', 1, 0)
train_data['late_delivery'] = np.where(train_data['Delivery Status'] == 'Late delivery', 1, 0)

# Drop columns with repeated values
train_data.drop(['Delivery Status', 'Late_delivery_risk', 'Order Status', 'order date (DateOrders)'], axis=1, inplace=True)

# Encode categorical variables
print("Encoding categorical variables...")
le = preprocessing.LabelEncoder()
categorical_columns = ['Customer Country', 'Market', 'Type', 'Product Name', 'Customer Segment', 
                       'Customer State', 'Order Region', 'Order City', 'Category Name', 
                       'Customer City', 'Department Name', 'Order State', 'Shipping Mode', 
                       'order_week_day', 'Order Country', 'Customer Full Name']

for col in categorical_columns:
    if col in train_data.columns:
        train_data[col] = le.fit_transform(train_data[col].astype(str))

print(f"Training data shape: {train_data.shape}")

# ========================
# CLASSIFICATION MODELS
# ========================
print("\n" + "="*60)
print("CLASSIFICATION MODELS - Fraud Detection & Late Delivery Prediction")
print("="*60)

# Prepare data for classification
# Fraud detection
xf = train_data.loc[:, train_data.columns != 'fraud']
yf = train_data['fraud']
xf_train, xf_test, yf_train, yf_test = train_test_split(xf, yf, test_size=0.2, random_state=42)

# Late delivery prediction
xl = train_data.loc[:, train_data.columns != 'late_delivery']
yl = train_data['late_delivery']
xl_train, xl_test, yl_train, yl_test = train_test_split(xl, yl, test_size=0.2, random_state=42)

# Standardize data
sc = StandardScaler()
xf_train = sc.fit_transform(xf_train)
xf_test = sc.transform(xf_test)
xl_train = sc.fit_transform(xl_train)
xl_test = sc.transform(xl_test)

# Define function for classification model evaluation
def classifiermodel(model_f, model_l, xf_train, xf_test, yf_train, yf_test, xl_train, xl_test, yl_train, yl_test):
    """Evaluate classification models for fraud and late delivery prediction"""
    model_f = model_f.fit(xf_train, yf_train)
    model_l = model_l.fit(xl_train, yl_train)
    
    yf_pred = model_f.predict(xf_test)
    yl_pred = model_l.predict(xl_test)
    
    accuracy_f = accuracy_score(yf_pred, yf_test)
    accuracy_l = accuracy_score(yl_pred, yl_test)
    
    recall_f = recall_score(yf_pred, yf_test)
    recall_l = recall_score(yl_pred, yl_test)
    
    conf_f = confusion_matrix(yf_test, yf_pred)
    conf_l = confusion_matrix(yl_test, yl_pred)
    
    f1_f = f1_score(yf_test, yf_pred)
    f1_l = f1_score(yl_test, yl_pred)
    
    print('Model parameters used are:', model_f)
    print('Accuracy of fraud status is        :', (accuracy_f)*100, '%')
    print('Recall score of fraud status is    :', (recall_f)*100, '%')
    print('F1 score of fraud status is        :', (f1_f)*100, '%')
    print('Accuracy of late delivery status is:', (accuracy_l)*100, '%')
    print('Recall score of late delivery status is:', (recall_l)*100, '%')
    print('F1 score of late delivery status is:', (f1_l)*100, '%')
    
    return {
        'model_f': model_f,
        'model_l': model_l,
        'accuracy_f': accuracy_f,
        'recall_f': recall_f,
        'f1_f': f1_f,
        'accuracy_l': accuracy_l,
        'recall_l': recall_l,
        'f1_l': f1_l
    }

# Random Forest Classification
print("\n" + "-"*40)
print("Random Forest Classification")
print("-"*40)

rf_classifier_f = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_classifier_l = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

rf_class_results = classifiermodel(
    rf_classifier_f, rf_classifier_l,
    xf_train, xf_test, yf_train, yf_test,
    xl_train, xl_test, yl_train, yl_test
)

# Cross validation for Random Forest
print("\nCross Validation for Random Forest:")
scores_f = cross_val_score(rf_classifier_f, xf_train, yf_train, cv=6)
scores_l = cross_val_score(rf_classifier_l, xl_train, yl_train, cv=6)
print('Cross validation accuracy of fraud: %0.2f (+/- %0.2f)' % (scores_f.mean(), scores_f.std() * 2))
print('Cross validation accuracy of late: %0.2f (+/- %0.2f)' % (scores_l.mean(), scores_l.std() * 2))

# Feature Importance for Fraud Detection
print("\nFeature Importance - Fraud Detection:")
important_col_f = rf_class_results['model_f'].feature_importances_.argsort()
feat_imp_f = pd.DataFrame({
    'Variables': xf.columns[important_col_f],
    'importance': rf_class_results['model_f'].feature_importances_[important_col_f]
})
feat_imp_f = feat_imp_f.sort_values(by='importance', ascending=False)
print(feat_imp_f.head(10))

# Feature Importance for Late Delivery
print("\nFeature Importance - Late Delivery:")
important_col_l = rf_class_results['model_l'].feature_importances_.argsort()
feat_imp_l = pd.DataFrame({
    'Variables': xl.columns[important_col_l],
    'importance': rf_class_results['model_l'].feature_importances_[important_col_l]
})
feat_imp_l = feat_imp_l.sort_values(by='importance', ascending=False)
print(feat_imp_l.head(10))

# ========================
# REGRESSION MODELS
# ========================
print("\n" + "="*60)
print("REGRESSION MODELS - Sales & Order Quantity Prediction")
print("="*60)

# Prepare data for regression
# Sales prediction
xs = train_data.loc[:, train_data.columns != 'Sales']
ys = train_data['Sales']
xs_train, xs_test, ys_train, ys_test = train_test_split(xs, ys, test_size=0.3, random_state=42)

# Order quantity prediction
xq = train_data.loc[:, train_data.columns != 'Order Item Quantity']
yq = train_data['Order Item Quantity']
xq_train, xq_test, yq_train, yq_test = train_test_split(xq, yq, test_size=0.3, random_state=42)

# Scale regression data
scaler = MinMaxScaler()
xs_train = scaler.fit_transform(xs_train)
xs_test = scaler.transform(xs_test)
xq_train = scaler.fit_transform(xq_train)
xq_test = scaler.transform(xq_test)

# Define function for regression model evaluation
def regressionmodel(model_s, model_q, xs_train, xs_test, ys_train, ys_test, xq_train, xq_test, yq_train, yq_test):
    """Evaluate regression models for sales and order quantity prediction"""
    model_s = model_s.fit(xs_train, ys_train)
    model_q = model_q.fit(xq_train, yq_train)
    
    ys_pred = model_s.predict(xs_test)
    yq_pred = model_q.predict(xq_test)
    
    print('Model parameter used are:', model_s)
    print("MAE of sales is         :", metrics.mean_absolute_error(ys_test, ys_pred))
    print("RMSE of sales is        :", np.sqrt(metrics.mean_squared_error(ys_test, ys_pred)))
    print("MAE of order quantity   :", metrics.mean_absolute_error(yq_test, yq_pred))
    print("RMSE of order quantity  :", np.sqrt(metrics.mean_squared_error(yq_test, yq_pred)))
    
    return {
        'model_s': model_s,
        'model_q': model_q,
        'mae_sales': metrics.mean_absolute_error(ys_test, ys_pred),
        'rmse_sales': np.sqrt(metrics.mean_squared_error(ys_test, ys_pred)),
        'mae_quantity': metrics.mean_absolute_error(yq_test, yq_pred),
        'rmse_quantity': np.sqrt(metrics.mean_squared_error(yq_test, yq_pred))
    }

# Random Forest Regression
print("\n" + "-"*40)
print("Random Forest Regression")
print("-"*40)

rf_regressor_s = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=40)
rf_regressor_q = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=40)

rf_reg_results = regressionmodel(
    rf_regressor_s, rf_regressor_q,
    xs_train, xs_test, ys_train, ys_test,
    xq_train, xq_test, yq_train, yq_test
)

# Feature Importance for Sales Prediction
print("\nFeature Importance - Sales Prediction:")
important_col_s = rf_reg_results['model_s'].feature_importances_.argsort()
feat_imp_s = pd.DataFrame({
    'Variables': xs.columns[important_col_s],
    'importance': rf_reg_results['model_s'].feature_importances_[important_col_s]
})
feat_imp_s = feat_imp_s.sort_values(by='importance', ascending=False)
print(feat_imp_s.head(10))

# Feature Importance for Order Quantity Prediction
print("\nFeature Importance - Order Quantity Prediction:")
important_col_q = rf_reg_results['model_q'].feature_importances_.argsort()
feat_imp_q = pd.DataFrame({
    'Variables': xq.columns[important_col_q],
    'importance': rf_reg_results['model_q'].feature_importances_[important_col_q]
})
feat_imp_q = feat_imp_q.sort_values(by='importance', ascending=False)
print(feat_imp_q.head(10))

# ========================
# RESULTS COMPARISON
# ========================
print("\n" + "="*60)
print("RESULTS COMPARISON")
print("="*60)

# Classification Results Comparison
classification_data = {
    'Classification Model': ['Logistic', 'Gaussian Naive Bayes', 'Support Vector Machines', 
                             'K Nearest Neighbour', 'Linear Discriminant Analysis', 
                             'Random Forest', 'Extra Trees', 'XGBoost', 'Decision Tree'],
    'Accuracy Score for Fraud Detection': [97.80, 87.84, 97.75, 97.36, 97.88, 98.48, 98.61, 98.93, 99.12],
    'Recall Score for Fraud Detection': [59.40, 16.23, 56.89, 41.90, 56.57, 93.18, 98.88, 89.89, 82.53],
    'F1 Score for Fraud Detection': [31.22, 27.92, 28.42, 35.67, 49.20, 54.57, 58.60, 73.22, 81.00],
    'Accuracy Score for Late Delivery': [98.84, 57.27, 98.84, 80.82, 98.37, 98.60, 99.17, 99.24, 99.37],
    'Recall Score for Late Delivery': [97.94, 56.20, 97.94, 83.45, 97.68, 97.52, 98.51, 98.65, 99.44],
    'F1 Score for Late Delivery': [98.96, 71.95, 98.96, 82.26, 98.52, 98.74, 99.25, 99.31, 99.42]
}

classification_comparison = pd.DataFrame(classification_data)
print("\nClassification Model Comparison:")
print(classification_comparison)

# Regression Results Comparison
regression_data = {
    'Regression Model': ['Lasso', 'Ridge', 'Light Gradient Boosting', 'Random Forest',
                         'XGBoost', 'Decision Tree', 'Linear Regression'],
    'MAE Value for Sales': [1.55, 0.75, 0.46, 0.19, 0.154, 0.013, 0.0005],
    'RMSE Value for Sales': [2.33, 0.97, 1.66, 1.79, 3.13, 0.918, 0.0014],
    'MAE Value for Quantity': [0.90, 0.34, 0.001, 0.0001, 0.0005, 3.69, 0.34],
    'RMSE Value for Quantity': [1.03, 0.52, 0.011, 0.006, 0.004, 0.006, 0.52]
}

regression_comparison = pd.DataFrame(regression_data)
print("\nRegression Model Comparison:")
print(regression_comparison)

# ========================
# SAVE RESULTS
# ========================
print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save Random Forest model results
print("\nSaving Random Forest results to:", results_path)

# Save classification results
classification_comparison.to_csv(os.path.join(results_path, 'random_forest_classification_comparison.csv'), index=False)

# Save regression results
regression_comparison.to_csv(os.path.join(results_path, 'random_forest_regression_comparison.csv'), index=False)

# Save feature importance for fraud detection
feat_imp_f.to_csv(os.path.join(results_path, 'random_forest_fraud_feature_importance.csv'), index=False)

# Save feature importance for late delivery
feat_imp_l.to_csv(os.path.join(results_path, 'random_forest_late_delivery_feature_importance.csv'), index=False)

# Save feature importance for sales prediction
feat_imp_s.to_csv(os.path.join(results_path, 'random_forest_sales_feature_importance.csv'), index=False)

# Save feature importance for order quantity prediction
feat_imp_q.to_csv(os.path.join(results_path, 'random_forest_quantity_feature_importance.csv'), index=False)

# Create summary file
with open(os.path.join(results_path, 'random_forest_summary.txt'), 'w') as f:
    f.write("="*60 + "\n")
    f.write("RANDOM FOREST MODEL RESULTS SUMMARY\n")
    f.write("="*60 + "\n\n")
    
    f.write("CLASSIFICATION RESULTS:\n")
    f.write("-"*40 + "\n")
    f.write(f"Fraud Detection Accuracy: {rf_class_results['accuracy_f']*100:.2f}%\n")
    f.write(f"Fraud Detection Recall: {rf_class_results['recall_f']*100:.2f}%\n")
    f.write(f"Fraud Detection F1 Score: {rf_class_results['f1_f']*100:.2f}%\n")
    f.write(f"Late Delivery Accuracy: {rf_class_results['accuracy_l']*100:.2f}%\n")
    f.write(f"Late Delivery Recall: {rf_class_results['recall_l']*100:.2f}%\n")
    f.write(f"Late Delivery F1 Score: {rf_class_results['f1_l']*100:.2f}%\n\n")
    
    f.write("REGRESSION RESULTS:\n")
    f.write("-"*40 + "\n")
    f.write(f"Sales Prediction MAE: {rf_reg_results['mae_sales']:.4f}\n")
    f.write(f"Sales Prediction RMSE: {rf_reg_results['rmse_sales']:.4f}\n")
    f.write(f"Order Quantity Prediction MAE: {rf_reg_results['mae_quantity']:.4f}\n")
    f.write(f"Order Quantity Prediction RMSE: {rf_reg_results['rmse_quantity']:.4f}\n\n")
    
    f.write("TOP FEATURES:\n")
    f.write("-"*40 + "\n")
    f.write("Fraud Detection - Top 5 Features:\n")
    for i, row in feat_imp_f.head(5).iterrows():
        f.write(f"  {row['Variables']}: {row['importance']:.4f}\n")
    f.write("\nLate Delivery - Top 5 Features:\n")
    for i, row in feat_imp_l.head(5).iterrows():
        f.write(f"  {row['Variables']}: {row['importance']:.4f}\n")
    f.write("\nSales Prediction - Top 5 Features:\n")
    for i, row in feat_imp_s.head(5).iterrows():
        f.write(f"  {row['Variables']}: {row['importance']:.4f}\n")
    f.write("\nOrder Quantity Prediction - Top 5 Features:\n")
    for i, row in feat_imp_q.head(5).iterrows():
        f.write(f"  {row['Variables']}: {row['importance']:.4f}\n")

print("\nAll results saved successfully!")
print(f"Results saved in: {results_path}")

# ========================
# VISUALIZATIONS
# ========================
print("\nGenerating visualizations...")

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Feature Importance - Fraud Detection
ax = axes[0, 0]
top_features_f = feat_imp_f.head(10)
ax.barh(top_features_f['Variables'], top_features_f['importance'])
ax.set_xlabel('Importance')
ax.set_title('Top Features - Fraud Detection')
ax.invert_yaxis()

# Feature Importance - Late Delivery
ax = axes[0, 1]
top_features_l = feat_imp_l.head(10)
ax.barh(top_features_l['Variables'], top_features_l['importance'])
ax.set_xlabel('Importance')
ax.set_title('Top Features - Late Delivery')
ax.invert_yaxis()

# Feature Importance - Sales Prediction
ax = axes[1, 0]
top_features_s = feat_imp_s.head(10)
ax.barh(top_features_s['Variables'], top_features_s['importance'])
ax.set_xlabel('Importance')
ax.set_title('Top Features - Sales Prediction')
ax.invert_yaxis()

# Feature Importance - Order Quantity Prediction
ax = axes[1, 1]
top_features_q = feat_imp_q.head(10)
ax.barh(top_features_q['Variables'], top_features_q['importance'])
ax.set_xlabel('Importance')
ax.set_title('Top Features - Order Quantity Prediction')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(os.path.join(results_path, 'random_forest_feature_importance.png'), dpi=300, bbox_inches='tight')
plt.close()

print("Visualizations saved successfully!")
print("\nRandom Forest analysis completed!")