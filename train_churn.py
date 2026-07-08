import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("data/churn.csv")
df = df.dropna()

df.columns = df.columns.str.replace(" ", "_")

y = df["Churn"]

X = df.drop("Churn", axis=1)

drop_cols = ["CustomerID", "Total_Spend", "Last_Interaction"]

for col in drop_cols:
    if col in X.columns:
        X = X.drop(col, axis=1)

X = pd.get_dummies(X, drop_first=True)

joblib.dump(X.columns, "churn_columns.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "model_churn.pkl")

print("\n✅ Churn model trained successfully!")