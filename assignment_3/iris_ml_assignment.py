# ==========================================
# IMPORT LIBRARIES
# ==========================================

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 50)
print("IRIS DATASET PREPROCESSING")
print("=" * 50)

df = pd.read_csv("iris.csv")

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# UNDERSTANDING DATASET
# ==========================================

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

# ==========================================
# MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

df = df.fillna(df.mode().iloc[0])

# ==========================================
# DUPLICATES
# ==========================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nDuplicates After Removal:")
print(df.duplicated().sum())

# ==========================================
# DATA TYPES
# ==========================================

print("\nData Types:")
print(df.dtypes)

# ==========================================
# CATEGORICAL VARIABLES
# ==========================================

print("\nUnique Species:")
print(df["species"].unique())

df = pd.get_dummies(
    df,
    columns=["species"],
    drop_first=True
)

print("\nAfter Encoding:")
print(df.head())

# ==========================================
# OUTLIER DETECTION
# ==========================================

print("\nOutlier Detection")

numeric_df = df.select_dtypes(
    include=["float64", "int64"]
)

Q1 = numeric_df.quantile(0.25)
Q3 = numeric_df.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outlier_mask = (
    (numeric_df < lower_limit) |
    (numeric_df > upper_limit)
).any(axis=1)

df = df[~outlier_mask]

print("Shape After Outlier Removal:")
print(df.shape)

# ==========================================
# BOXPLOT
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(data=numeric_df)

plt.title("Outlier Detection Boxplot")

plt.show()

# ==========================================
# FEATURE SCALING
# ==========================================

print("\nFeature Scaling")

numeric_columns = df.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:

    minimum = df[column].min()
    maximum = df[column].max()

    df[column] = (
        (df[column] - minimum)
        /
        (maximum - minimum)
    )

print(df.head())

# ==========================================
# IRRELEVANT FEATURES
# ==========================================

print("\nIrrelevant Features:")

print("No irrelevant features found in Iris dataset.")

# ==========================================
# SKEWNESS
# ==========================================

print("\nSkewness:")

print(
    df.select_dtypes(
        include=np.number
    ).skew()
)

# ==========================================
# DISTRIBUTION PLOTS
# ==========================================

for column in numeric_columns:

    plt.figure(figsize=(5, 3))

    sns.histplot(
        df[column],
        kde=True
    )

    plt.title(column)

    plt.show()

# ==========================================
# CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# ==========================================
# MODEL TRAINING & EVALUATION
# ==========================================

print("\n" + "=" * 50)
print("MODEL TRAINING & EVALUATION")
print("=" * 50)

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ------------------------------------------
# Prepare Features and Target
# ------------------------------------------

X = df.drop(
    columns=["species_versicolor", "species_virginica"]
)

# Create a target variable
y = np.where(
    df["species_virginica"] == True,
    1,
    0
)

# ------------------------------------------
# Train Test Split
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------------
# Models
# ------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

# ------------------------------------------
# Train and Evaluate
# ------------------------------------------

for name, model in models.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    print(
        "Accuracy:",
        accuracy_score(y_test, y_pred)
    )

    print(
        "Precision:",
        precision_score(y_test, y_pred)
    )

    print(
        "Recall:",
        recall_score(y_test, y_pred)
    )

    print(
        "F1 Score:",
        f1_score(y_test, y_pred)
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred
        )
    )

print("\nAll Models Evaluated Successfully")
