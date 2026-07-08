from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# -------------------------
# LOAD BEHAVIOR MODELS
# -------------------------
model_freq = joblib.load("model_purchase_frequency.pkl")
model_sat = joblib.load("model_satisfaction_level.pkl")
model_cat = joblib.load("model_product_category.pkl")
behavior_columns = joblib.load("behavior_columns.pkl")

# -------------------------
# LOAD CHURN MODEL
# -------------------------
churn_model = joblib.load("model_churn.pkl")
churn_columns = joblib.load("churn_columns.pkl")


# -------------------------
# HOME PAGE
# -------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -------------------------
# CHURN PAGE
# -------------------------
@app.route("/churn")
def churn():
    return render_template("churn.html")


# -------------------------
# BEHAVIOR PREDICTION
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    input_dict = request.form.to_dict()

    for key in input_dict:
        try:
            input_dict[key] = float(input_dict[key])
        except:
            pass

    data = pd.DataFrame([input_dict])
    data = pd.get_dummies(data)
    data = data.reindex(columns=behavior_columns, fill_value=0)

    freq = model_freq.predict(data)[0]
    satisfaction = model_sat.predict(data)[0]
    category = model_cat.predict(data)[0]

    summary = (
        f"Customer shows {freq} purchase frequency with a {satisfaction} "
        f"satisfaction level. The most likely interested product category is {category}."
    )

    return render_template("index.html", summary=summary)


# -------------------------
# CHURN PREDICTION
# -------------------------
@app.route("/predict_churn", methods=["POST"])
def predict_churn():
    input_dict = request.form.to_dict()

    for key in input_dict:
        try:
            input_dict[key] = float(input_dict[key])
        except:
            pass

    data = pd.DataFrame([input_dict])
    data = pd.get_dummies(data)
    data = data.reindex(columns=churn_columns, fill_value=0)

    # Use probability instead of direct prediction
    churn_probability = churn_model.predict_proba(data)[0][1]

    # Adjust this threshold if needed
    threshold = 0.65

    #if churn_probability >= threshold:
  #      result = "High Risk of Churn"
  #  else:
      #  result = "Customer Likely to Stay"

    if churn_probability >= 0.70:
        result = "High Risk of Churn"
    elif 0.50 < churn_probability < 0.70:
        result = "Medium Risk of Churn"
    else:
        result = "Customer Likely to Stay"

    probability_text = f"Churn probability: {round(churn_probability * 100, 2)}%"

    return render_template(
        "churn.html",
        prediction=result,
        probability=probability_text
    )


# -------------------------
# INSIGHTS DASHBOARD
# -------------------------
@app.route("/insights")
def insights():
    df = pd.read_csv("data/customer_behavior_improved.csv")
    df = df.dropna()

    age_distribution = df["age"].value_counts().sort_index().to_dict()

    df["satisfaction_level"] = df["satisfaction_score"].apply(
        lambda x: "Low" if x <= 4 else "Medium" if x <= 6 else "High"
    )


    df["income_level"] = pd.cut(
        df["income"],
        bins=[0, 15000, 30000, 45000, 100000],
        labels=["Low", "Medium", "High", "Very High"]
    )

    df["purchase_level"] = pd.cut(
        df["purchase_amount"],
        bins=[0, 8000, 16000, 25000],
        labels=["Low", "Medium", "High"]
    )

    income_avg = round(float(df["income"].mean()), 2)
    income_max = round(float(df["income"].max()), 2)
    income_min = round(float(df["income"].min()), 2)
    purchase_avg = round(float(df["purchase_amount"].mean()), 2)
    total_customers = int(len(df))

    avg_purchase_by_category = (
        df.groupby("product_category")["purchase_amount"].mean().round(2).to_dict()
    )

    avg_income_by_region = (
        df.groupby("region")["income"].mean().round(2).to_dict()
    )

    scatter_data = df[["income", "purchase_amount"]].sample(
        min(300, len(df)), random_state=42
    ).to_dict(orient="records")

    return render_template(
        "insights.html",
        total_customers=total_customers,
        income_avg=income_avg,
        income_max=income_max,
        income_min=income_min,
        purchase_avg=purchase_avg,
        age_distribution=age_distribution,

        gender_data=df["gender"].value_counts().to_dict(),
        education_data=df["education"].value_counts().to_dict(),
        region_data=df["region"].value_counts().to_dict(),

        loyalty_counts=df["loyalty_status"].value_counts().to_dict(),
        purchase_frequency_data=df["purchase_frequency"].value_counts().to_dict(),
        product_category_data=df["product_category"].value_counts().to_dict(),
        satisfaction_level_data=df["satisfaction_level"].value_counts().to_dict(),
        promotion_usage_data=df["promotion_usage"].value_counts().to_dict(),

        income_level_data=df["income_level"].value_counts().sort_index().to_dict(),
        purchase_level_data=df["purchase_level"].value_counts().sort_index().to_dict(),
        avg_purchase_by_category=avg_purchase_by_category,
        avg_income_by_region=avg_income_by_region,
        scatter_data=scatter_data
    )


# -------------------------
# RUN APP
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)