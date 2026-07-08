import pandas as pd
import numpy as np

np.random.seed(42)

df = pd.read_csv("data/customer_behavior.csv")
df = df.dropna()

df["income"] = pd.to_numeric(df["income"], errors="coerce")
df["purchase_amount"] = pd.to_numeric(df["purchase_amount"], errors="coerce")
df["promotion_usage"] = pd.to_numeric(df["promotion_usage"], errors="coerce")

df = df.dropna()

def generate_frequency(row):
    amount = row["purchase_amount"]
    r = np.random.rand()

    if amount > 16000:
        return "frequent" if r < 0.80 else np.random.choice(["occasional", "rare"])
    elif amount > 8000:
        return "occasional" if r < 0.75 else np.random.choice(["frequent", "rare"])
    else:
        return "rare" if r < 0.80 else np.random.choice(["occasional", "frequent"])

df["purchase_frequency"] = df.apply(generate_frequency, axis=1)

def generate_category(row):
    income = row["income"]
    r = np.random.rand()

    if income > 40000:
        return "Electronics" if r < 0.75 else np.random.choice(["Clothing", "Books", "Food"])
    elif income > 25000:
        return "Clothing" if r < 0.70 else np.random.choice(["Electronics", "Books", "Food"])
    elif income > 15000:
        return "Books" if r < 0.70 else np.random.choice(["Clothing", "Food", "Electronics"])
    else:
        return "Food" if r < 0.75 else np.random.choice(["Books", "Clothing", "Electronics"])

df["product_category"] = df.apply(generate_category, axis=1)

def generate_satisfaction(row):
    score = 0

    if row["purchase_amount"] > 16000:
        score += 3
    elif row["purchase_amount"] > 8000:
        score += 2
    else:
        score += 1

    if row["income"] > 35000:
        score += 1

    if row["promotion_usage"] == 1:
        score += 1

    score += np.random.randint(0, 4)

    if score <= 3:
        return 3
    elif score <= 5:
        return 5
    else:
        return 8

df["satisfaction_score"] = df.apply(generate_satisfaction, axis=1)

def generate_loyalty(row):
    r = np.random.rand()

    if row["purchase_amount"] > 16000 and row["purchase_frequency"] == "frequent":
        return "Gold" if r < 0.75 else np.random.choice(["Silver", "Regular"])
    elif row["purchase_amount"] > 8000:
        return "Silver" if r < 0.70 else np.random.choice(["Gold", "Regular"])
    else:
        return "Regular" if r < 0.80 else np.random.choice(["Silver", "Gold"])

df["loyalty_status"] = df.apply(generate_loyalty, axis=1)

df.to_csv("data/customer_behavior_improved.csv", index=False)

print("✅ Improved realistic dataset created: customer_behavior_improved.csv")
print(df["purchase_frequency"].value_counts())
print(df["product_category"].value_counts())
print(df["satisfaction_score"].value_counts())
print(df["loyalty_status"].value_counts())