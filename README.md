# Customer Churn Prediction

## Project Overview

This project uses Python and machine learning to analyse customer churn and predict whether customers are likely to leave a telecommunications company.

The aim is to identify patterns in customer behaviour and understand which factors are associated with customer churn.

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- Total customers: 7,043
- Original columns: 21
- Target variable: Churn

## Tools and Technologies

- Python
- Pandas
- Matplotlib
- Scikit-learn
- VS Code

## Project Steps

1. Loaded and explored the dataset.
2. Cleaned missing values.
3. Analysed customer churn patterns.
4. Created visualisations.
5. Prepared categorical data for machine learning.
6. Split the data into training and testing sets.
7. Built a Logistic Regression model.
8. Evaluated and compared two model configurations.

## Key Findings

- Overall customer churn rate was 26.54%.
- Month-to-month contracts had a churn rate of 42.71%.
- Customers who left had a lower average tenure.
- Customers using electronic checks had a higher churn rate.

## Model Results

| Metric | Original Model | Improved Model |
|---|---:|---:|
| Accuracy | 80.7% | 74.0% |
| Churn Recall | 57% | 79% |

The improved model identified more customers who actually left, although its overall accuracy was lower.

## Conclusion

This project demonstrates how data analysis and machine learning can be used to understand customer behaviour and predict customer churn.

The results show that class weighting improved the model's ability to identify customers who left the company.

## Project Visualisations

### 1. Customer Churn Distribution
![Customer Churn Distribution](images/churn_distribution.png)

### 2. Churn Rate by Contract Type
![Churn Rate by Contract Type](images/contract_churn.png)

### 3. Model Accuracy Comparison
![Model Accuracy Comparison](images/model_accuracy_comparison.png)