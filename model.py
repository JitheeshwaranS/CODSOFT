# Titanic Survival Prediction
print("Program started")
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/Titanic-Dataset.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# -----------------------------
# Handle Missing Values
# -----------------------------

# Fill Age with median
age_imputer = SimpleImputer(strategy="median")
df["Age"] = age_imputer.fit_transform(df[["Age"]])

# Fill Embarked with most frequent value
embarked_imputer = SimpleImputer(strategy="most_frequent")
df["Embarked"] = embarked_imputer.fit_transform(df[["Embarked"]]).ravel()

# Drop Cabin due to many missing values
if "Cabin" in df.columns:
    df.drop("Cabin", axis=1, inplace=True)

# -----------------------------
# Encode Categorical Columns
# -----------------------------

encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])
df["Embarked"] = encoder.fit_transform(df["Embarked"])

# -----------------------------
# Feature Selection
# -----------------------------

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

X = df[features]
y = df["Survived"]

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Model Training
# -----------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Custom Prediction Example
# -----------------------------

sample_passenger = pd.DataFrame({
    "Pclass": [1],
    "Sex": [0],      # female
    "Age": [30],
    "SibSp": [0],
    "Parch": [0],
    "Fare": [100],
    "Embarked": [2]
})

prediction = model.predict(sample_passenger)

print("\nSample Passenger Prediction:")

if prediction[0] == 1:
    print("Passenger would SURVIVE")
else:
    print("Passenger would NOT SURVIVE")
import joblib
joblib.dump(model, "titanic_model.pkl")
print("Model saved successfully!")
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Create confusion matrix plot
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

plt.title("Titanic Survival Prediction - Confusion Matrix")

# Save image to results folder
plt.savefig("results/confusion_matrix.png")

plt.show()