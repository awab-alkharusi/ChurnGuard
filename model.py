import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

def load_and_clean_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    
    # Drop customerID - not useful for prediction
    df = df.drop("customerID", axis=1)
    
    # Fix TotalCharges - it's a string, convert to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    
    # Convert Yes/No columns to 1/0
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    
    # Encode all remaining string columns as numbers
    le = LabelEncoder()
    string_cols = df.select_dtypes(include="str").columns
    for col in string_cols:
        df[col] = le.fit_transform(df[col])
    
    return df

def train_models():
    df = load_and_clean_data()
    
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train Logistic Regression
    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test))
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    
    print(f"Logistic Regression accuracy: {lr_acc:.4f}")
    print(f"Random Forest accuracy: {rf_acc:.4f}")
    print(f"\nRandom Forest Classification Report:")
    print(classification_report(y_test, rf.predict(X_test)))
    
    # Save both models
    os.makedirs("model", exist_ok=True)
    with open("model/churn_model_lr.pkl", "wb") as f:
        pickle.dump(lr, f)
    with open("model/churn_model_rf.pkl", "wb") as f:
        pickle.dump(rf, f)
    
    # Save feature names
    with open("model/features.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)
    
    print("\nModels saved.")
    return lr_acc, rf_acc

if __name__ == "__main__":
    train_models()