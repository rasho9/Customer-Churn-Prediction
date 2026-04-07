import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------
# Preprocessing Function
# -------------------------
def load_and_preprocess(filepath):
    # Load CSV
    df = pd.read_csv(filepath)

    # Clean whitespace and handle numeric conversion
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Fill numeric NaNs (like in TotalCharges) with 0 or median
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # Drop ID column
    if 'customerID' in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # FIX: Encode the target first, then handle features
    # This prevents the global replace from breaking the mapping
    df['Churn'] = df['Churn'].map({"Yes": 1, "No": 0})
    
    # Drop rows where target is NaN
    df = df.dropna(subset=['Churn'])

    # One-hot encode categorical variables (includes Yes/No features)
    df = pd.get_dummies(df, drop_first=True)

    return df

# -------------------------
# Load Data
# -------------------------
# Using relative path based on your VS Code structure
data_path = os.path.join("customer-churn-ml", "data", "churn_data.csv")

if not os.path.exists(data_path):
    print(f"❌ Error: Data file not found at {data_path}")
else:
    df = load_and_preprocess(data_path)

    # -------------------------
    # Features & Target
    # -------------------------
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    print("Target unique values:", y.unique())
    print("NaN in target:", y.isna().sum()) 

    features = list(X.columns)

    # -------------------------
    # Split Data
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -------------------------
    # Scaling
    # -------------------------
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # -------------------------
    # Training
    # -------------------------
    param_grid = {
        'n_estimators': [100],
        'max_depth': [10, 20],
    }

    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3)
    grid.fit(X_train, y_train)

    model = grid.best_estimator_

    # -------------------------
    # Evaluation & Saving
    # -------------------------
    y_pred = model.predict(X_test)
    print("Final Accuracy:", accuracy_score(y_test, y_pred))

    model_dir = os.path.join("customer-churn-ml", "model")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    pickle.dump(model, open(os.path.join(model_dir, "model.pkl"), "wb"))
    pickle.dump(scaler, open(os.path.join(model_dir, "scaler.pkl"), "wb"))
    pickle.dump(features, open(os.path.join(model_dir, "features.pkl"), "wb"))

    print("✅ Training & saving done!")