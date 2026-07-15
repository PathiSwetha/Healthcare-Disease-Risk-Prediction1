import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("data/stroke.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())

# -----------------------------
# DATA CLEANING
# -----------------------------

df["bmi"] = df["bmi"].fillna(df["bmi"].median())

df.drop_duplicates(inplace=True)

if "id" in df.columns:
    df.drop("id", axis=1, inplace=True)

# -----------------------------
# LABEL ENCODING
# -----------------------------

encoder = LabelEncoder()

cols = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

for col in cols:
    df[col] = encoder.fit_transform(df[col])

print(df.head())
# -----------------------------
# DISEASE DISTRIBUTION
# -----------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="stroke",data=df,palette="Set2")
plt.title("Disease Distribution")
plt.savefig("images/disease_distribution.png")
plt.close()

# -----------------------------
# AGE DISTRIBUTION
# -----------------------------

plt.figure(figsize=(6,4))
sns.histplot(df["age"],bins=25,kde=True,color="blue")
plt.title("Age Distribution")
plt.savefig("images/age_distribution.png")
plt.close()

# -----------------------------
# BMI DISTRIBUTION
# -----------------------------

plt.figure(figsize=(6,4))
sns.histplot(df["bmi"],bins=20,color="green")
plt.title("BMI Distribution")
plt.savefig("images/bmi_distribution.png")
plt.close()

# -----------------------------
# GLUCOSE DISTRIBUTION
# -----------------------------

plt.figure(figsize=(6,4))
sns.histplot(df["avg_glucose_level"],bins=25,color="orange")
plt.title("Glucose Distribution")
plt.savefig("images/glucose_distribution.png")
plt.close()

# -----------------------------
# GENDER DISTRIBUTION
# -----------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="gender",data=df,palette="pastel")
plt.title("Gender Distribution")
plt.savefig("images/gender_distribution.png")
plt.close()

# -----------------------------
# CORRELATION MATRIX
# -----------------------------

plt.figure(figsize=(12,10))
sns.heatmap(df.corr(),annot=True,cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.close()
# -----------------------------
# FEATURES & TARGET
# -----------------------------

X = df.drop("stroke", axis=1)
y = df["stroke"]

# -----------------------------
# FEATURE SCALING
# -----------------------------

scaler = StandardScaler()

X = scaler.fit_transform(X)

joblib.dump(scaler, "models/scaler.pkl")

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -----------------------------
# LOGISTIC REGRESSION
# -----------------------------

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

pred = lr.predict(X_test)

print("\n========== Logistic Regression ==========")
print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1 Score :", f1_score(y_test, pred))

print(classification_report(y_test, pred))

cm = confusion_matrix(y_test, pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png")
plt.close()

joblib.dump(lr, "models/logistic_model.pkl")

# -----------------------------
# RANDOM FOREST
# -----------------------------

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\n========== Random Forest ==========")
print("Accuracy :", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred))
print("Recall   :", recall_score(y_test, rf_pred))
print("F1 Score :", f1_score(y_test, rf_pred))

joblib.dump(rf, "models/random_forest.pkl")

# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------

importance = pd.Series(
    rf.feature_importances_,
    index=df.drop("stroke", axis=1).columns
)

importance.sort_values().plot(
    kind="barh",
    figsize=(8,6),
    color="teal"
)

plt.title("Risk Factor Analysis")
plt.tight_layout()
plt.savefig("images/feature_importance.png")
plt.close()

print("\n=====================================")
print("Healthcare Analytics Project Completed")
print("=====================================")
