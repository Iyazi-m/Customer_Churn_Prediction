from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

csv_path = Path(__file__).resolve().parent / "Telco-Customer-Churn.csv"
data = pd.read_csv(csv_path)
print(data.head())

print("Dataset shape")
print(data.shape)

print("\nColumn name")
print(data.columns)

print("\nDataset information")
print(data.info())

print("\nMissing values")
print(data.isnull().sum())

print(data.dtypes)
print(data["TotalCharges"].unique()[:20])

data["TotalCharges"]=pd.to_numeric(data["TotalCharges"], errors='coerce')
print(data["TotalCharges"].dtype)

print("\nMissing values after conversion")
print(data["TotalCharges"].isnull().sum())

missing_data = data[data["TotalCharges"].isnull()]

print(missing_data[["customerID", "tenure", "TotalCharges"]])

data["TotalCharges"] = data["TotalCharges"].fillna(0)

print("Missing values remaining:")
print(data["TotalCharges"].isnull().sum())

print(data["Churn"].value_counts())

#Calculating the customer's churn rate
total_customers = len(data)

customers_left = (data["Churn"] == "Yes").sum()

churn_rate = (customers_left / total_customers) * 100

print("Total customers:", total_customers)
print("Customers who left:", customers_left)
print("Customer churn rate:", round(churn_rate, 2), "%")

print(data.groupby("Contract")["Churn"].value_counts())

#Calculate churn rate by contract
contract_churn = data.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print(contract_churn.round(2))

#Creating a graph
import matplotlib.pyplot as plt

contract_churn.plot(kind="bar")

plt.title("Customer Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()
plt.savefig("images/contract_churn.png")
plt.show()

#Analysing customer tenure
average_tenure = data.groupby("Churn")["tenure"].mean()

print("Average customer tenure:")
print(average_tenure.round(2))

#Investigating monthly charges
average_charges = data.groupby("Churn")["MonthlyCharges"].mean()

print("Average monthly charges:")
print(average_charges.round(2))

#Exploring payment methods
payment_churn = data.groupby("PaymentMethod")["Churn"].value_counts()

print(payment_churn)

#Calculating churn rate by payment method
payment_churn_rate = data.groupby("PaymentMethod")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print(payment_churn_rate.round(2))

#exploring customer demographics
senior_churn = data.groupby("SeniorCitizen")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print(senior_churn.round(2))

#examining internet services
internet_churn = data.groupby("InternetService")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print(internet_churn.round(2))

print(data.dtypes)

# Customer Churn Distribution

churn_counts = data["Churn"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(churn_counts.index, churn_counts.values)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("images/churn_distribution.png")
plt.show()

#Removing customerID
data = data.drop("customerID", axis=1)

print(data.head())

#Separating the target variable
X = data.drop("Churn", axis=1)

y = data["Churn"]

print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())

X = pd.get_dummies(X, drop_first=True)

print(X.head())

y = y.map({"No": 0, "Yes": 1})

print(y.head())

#Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

#Training our model
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )
)

model.fit(X_train, y_train)

print("Improved model training completed!")

predictions = model.predict(X_test)

print("New accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

print(classification_report(y_test, predictions))

# Make predictions using the testing data
predictions = model.predict(X_test)

print("Customer churn predictions:")
print(predictions[:20])

# Comparing predicted results with actual results

comparison = pd.DataFrame({
    "Actual Churn": y_test.values,
    "Predicted Churn": predictions
})

print(comparison.head(20))

#Calculating the accuracy of the model
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

#Generating a classification report
from sklearn.metrics import classification_report

print(classification_report(y_test, predictions))

#Creating a confusion matrix
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions)

print("Confusion Matrix:")
print(cm)

import matplotlib.pyplot as plt
import numpy as np

# Accuracy of both models
models = ["Original Model", "Improved Model"]
accuracies = [80.7, 74.0]

plt.figure(figsize=(8, 5))

plt.bar(models, accuracies)

plt.title("Comparison of Model Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 100)

# Displaying accuracy above each bar
for i, accuracy in enumerate(accuracies):
    plt.text(i, accuracy + 1, f"{accuracy}%",
             ha="center")

plt.tight_layout()
plt.savefig("images/model_accuracy_comparison.png")
plt.show()

# Final project findings

print("\n========== PROJECT SUMMARY ==========")

print("Total customers analysed:", len(data))

print("Overall churn rate:", round(churn_rate, 2), "%")

print("Original model accuracy: 80.7%")

print("Improved model accuracy: 74.0%")

print("Original model churn recall: 57%")

print("Improved model churn recall: 79%")

print("\nConclusion:")
print("The improved model identifies more customers")
print("who are likely to leave the company.")