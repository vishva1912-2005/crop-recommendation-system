"""
AI-Based Crop Recommendation System Using Machine Learning
------------------------------------------------------------
Indha file dataset-a vachu model train pannum.

Enna pannum:
1. Crop_recommendation.csv load pannum (2,200 records, 22 crops)
2. 80% train / 20% test split pannum
3. MinMaxScaler vachu features scale pannum
4. 4 models compare pannum: Random Forest, Naive Bayes, SVM, Decision Tree
5. Best model (Random Forest) + scaler-a model.pkl / scaler.pkl-aa save pannum

Run:  python train_model.py
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def find_dataset():
    """Dataset file-a kandupidi: first indha folder, illana parent folder."""
    candidates = [
        os.path.join(BASE_DIR, "Crop_recommendation.csv"),
        os.path.join(BASE_DIR, "..", "Crop_recommendation.csv"),
        "Crop_recommendation.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Crop_recommendation.csv kedakala! File-a indha folder-laye veinga."
    )


def main():
    dataset_path = find_dataset()
    print(f"Dataset: {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"Total records : {len(df)}")
    print(f"Total crops   : {df['label'].nunique()}")
    print(f"Missing values: {df.isnull().sum().sum()}")

    X = df[FEATURES].values
    y = df["label"]

    # 80% train (1,760 records), 20% test (440 records)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train records : {len(X_train)}")
    print(f"Test records  : {len(X_test)}")

    # Feature scaling (ella values-um 0 to 1 range-ku varum)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4 models compare pandrom
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(probability=True),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    print("\n--- Model Accuracy Comparison ---")
    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
        results[name] = accuracy
        print(f"{name:<15} : {accuracy * 100:.2f}%")

    # Random Forest dhaan final model:
    # - Highest accuracy
    # - predict_proba vachu Top-3 confidence % kudukalam
    # - Feature importance theriyum
    final_model = models["Random Forest"]
    print("\n--- Random Forest Classification Report ---")
    print(classification_report(y_test, final_model.predict(X_test_scaled)))

    joblib.dump(final_model, os.path.join(BASE_DIR, "model.pkl"))
    joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.pkl"))
    print("Saved: model.pkl")
    print("Saved: scaler.pkl")
    print("\nTraining mudinjiduchu! Ippo run pannunga: python app.py")


if __name__ == "__main__":
    main()
