# Titanic Survival Prediction

## Overview

This project predicts whether a passenger survived the Titanic disaster using Machine Learning. The model is trained on historical Titanic passenger data and uses features such as passenger class, gender, age, fare, and embarkation port to make predictions.

## Objective

The objective of this project is to build a classification model that can accurately predict passenger survival based on available passenger information.

## Dataset

The dataset contains information about Titanic passengers, including:

* Passenger Class (Pclass)
* Gender (Sex)
* Age
* Number of Siblings/Spouses (SibSp)
* Number of Parents/Children (Parch)
* Fare
* Embarked Port
* Survival Status (Target Variable)

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Seaborn

## Machine Learning Algorithm

* Logistic Regression

## Project Structure

```text
Titanic_Survival_Prediction/
│
├── data/
│   └── Titanic-Dataset.csv
│
├── results/
│   ├── confusion_matrix.png
│   └── survival_distribution.png
│
├── model.py
├── visualization.py
├── titanic_model.pkl
├── requirements.txt
└── README.md
```

## Features

* Data Cleaning and Preprocessing
* Handling Missing Values
* Label Encoding
* Train-Test Split
* Logistic Regression Model
* Performance Evaluation
* Confusion Matrix Visualization
* Model Saving using Joblib

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python model.py
```

## Generate Visualizations

```bash
python visualization.py
```

## Output

The project generates:

* Survival Prediction Model
* Accuracy Score
* Classification Report
* Confusion Matrix
* Saved Model File (`titanic_model.pkl`)
* Data Visualization Charts

## Internship Information

This project was developed as part of the CodSoft Data Science Internship Program.

## Author

Jitheeshwaran S
