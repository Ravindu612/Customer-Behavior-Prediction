import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import RandomOverSampler

df = pd.read_csv("data/customer_behavior_improved.csv")
df = df.dropna()

numeric_cols = ["age", "income", "purchase_amount", "promotion_usage", "satisfaction_score"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna()

def satisfaction_level(score):
    if score <= 4:
        return "low"
    elif score <= 6:
        return "medium"
    else:
        return "high"

df["satisfaction_level"] = df["satisfaction_score"].apply(satisfaction_level)

features = df.drop(
    ["id", "loyalty_status", "purchase_frequency", "satisfaction_score", "satisfaction_level", "product_category"],
    axis=1
)

X = pd.get_dummies(features, drop_first=True)

joblib.dump(X.columns, "behavior_columns.pkl")

targets = {
    "purchase_frequency": df["purchase_frequency"],
    "satisfaction_level": df["satisfaction_level"],
    "product_category": df["product_category"]
}

for name, y in targets.items():
    print(f"\nTraining model for: {name}")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    sampler = RandomOverSampler(random_state=42)
    X_train, y_train = sampler.fit_resample(X_train, y_train)

    model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_split=8,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred))

    joblib.dump(model, f"model_{name}.pkl")

print("\n✅ Behavior prediction models trained successfully!")