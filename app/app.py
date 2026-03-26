import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(page_title="IPO Performance Analyzer", layout="wide")

st.title("IPO Performance Analysis Dashboard")
st.markdown("Analyze historical IPO performance using machine learning insights.")
st.divider()

# ======================================================
# PROJECT PATH
# ======================================================

BASE_PATH = r"C:\Users\Yash Bhoir\OneDrive\YASH FINAL IPO PROJECT"

DATA_PATH = os.path.join(BASE_PATH, "data", "raw", "ipo_data.csv")
MODEL_PATH = os.path.join(BASE_PATH, "models", "ipo_xgb_model.pkl")
ENCODER_PATH = os.path.join(BASE_PATH, "models", "label_encoder.pkl")

# ======================================================
# FILE CHECK
# ======================================================

for path, name in [
    (DATA_PATH, "Dataset"),
    (MODEL_PATH, "Model"),
    (ENCODER_PATH, "Label Encoder")
]:
    if not os.path.exists(path):
        st.error(f"{name} not found at: {path}")
        st.stop()

# ======================================================
# LOAD DATA & MODEL
# ======================================================

data = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# ======================================================
# IPO SELECTION
# ======================================================

st.header("Select IPO to Analyze")

ipo_list = sorted(data["IPO_Name"].unique())
selected_ipo = st.selectbox("Search and Select IPO", ipo_list)

# ======================================================
# ANALYZE BUTTON
# ======================================================

if st.button("Analyze IPO"):

    ipo_data = data.loc[data["IPO_Name"].str.strip() == selected_ipo.strip()].copy()

    if len(ipo_data) == 0:
        st.error("IPO not found in dataset.")
        st.stop()

    row = ipo_data.iloc[0]

    st.write("DEBUG Company:", selected_ipo)
    st.write("DEBUG Revenue:", row["Revenue"])

    # ==================================================
    # DISPLAY FINANCIAL SNAPSHOT
    # ==================================================

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Financial Overview")
        st.dataframe(pd.DataFrame([{
            "Revenue": row["Revenue"],
            "Net Profit": row["Net_Profit"],
            "Profit Margin (%)": row["Profit_Margin"],
            "Debt/Equity": row["Debt_to_Equity"],
            "ROE (%)": row["Return_on_Equity"],
            "Total Assets": row["Total_Assets"],
            "Company Age": row["Company_Age"]
        }]), use_container_width=True)

    with col2:
        st.subheader("Subscription & Market Indicators")
        st.dataframe(pd.DataFrame([{
            "Retail Sub": row["Retail_Sub"],
            "QIB Sub": row["QIB_Sub"],
            "NII Sub": row["NII_Sub"],
            "GMP (%)": row["GMP_Percentage"],
            "VIX": row["VIX_Value"],
            "Market Sentiment": row["Market_Sentiment_Score"]
        }]), use_container_width=True)

    # ==================================================
    # ACTUAL RESULT
    # ==================================================

    st.subheader("Actual Listing Gain")
    st.success(f"{row['Listing_Gain_Percentage']:.2f}%")

    # ==================================================
    # FEATURE ENGINEERING (MATCH TRAINING)
    # ==================================================

    ipo_data["Total_Subscription"] = (
        ipo_data["Retail_Sub"] +
        ipo_data["QIB_Sub"] +
        ipo_data["NII_Sub"]
    )

    ipo_data["QIB_Retail_Ratio"] = (
        ipo_data["QIB_Sub"] /
        ipo_data["Retail_Sub"].replace(0, 1)
    )

    ipo_data["GMP_to_IssuePrice"] = (
        ipo_data["GMP_Percentage"] /
        ipo_data["Issue_Price"].replace(0, 1)
    )

    # ==================================================
    # MODEL INPUT
    # ==================================================

    drop_columns = ["IPO_Name", "Listing_Gain_Percentage"]

    X_input = ipo_data.drop(columns=drop_columns).iloc[[0]].copy()

    # Ensure required features exist
    for col in model.feature_names_in_:
        if col not in X_input.columns:
            X_input[col] = 0

    X_input = X_input[model.feature_names_in_]

    X_input.replace([np.inf, -np.inf], 0, inplace=True)
    X_input.fillna(0, inplace=True)

    # ==================================================
    # MODEL PREDICTION
    # ==================================================

    prediction = model.predict(X_input)
    prediction_label = label_encoder.inverse_transform(prediction)[0]

    st.subheader("Model Prediction")
    st.success(prediction_label)

    # ==================================================
    # PROBABILITY
    # ==================================================

    probabilities = model.predict_proba(X_input)[0]

    prob_df = pd.DataFrame({
        "Class": label_encoder.classes_,
        "Probability": probabilities
    })

    st.subheader("Prediction Probability")
    st.dataframe(prob_df, use_container_width=True)

    # ==================================================
    # VISUAL ANALYSIS (COMPACT GRAPHS)
    # ==================================================

    st.divider()
    st.subheader("Visual Analysis")

    col1, col2 = st.columns(2)

    # ---- Subscription Chart ----
    with col1:
        fig1, ax1 = plt.subplots(figsize=(4, 3))
        ax1.bar(
            ["Retail", "QIB", "NII"],
            [row["Retail_Sub"], row["QIB_Sub"], row["NII_Sub"]]
        )
        ax1.set_title("Subscription Distribution")
        st.pyplot(fig1)
        plt.close(fig1)

    # ---- Financial Chart ----
    with col2:
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        ax2.bar(
            ["Revenue", "Net Profit", "Assets"],
            [row["Revenue"], row["Net_Profit"], row["Total_Assets"]]
        )
        ax2.set_title("Financial Snapshot")
        st.pyplot(fig2)
        plt.close(fig2)

    # ==================================================
    # SUMMARY (ANALYTICAL, NOT JUST NUMBERS)
    # ==================================================

    st.divider()
    st.subheader("Analysis Summary")

    total_sub = row["Retail_Sub"] + row["QIB_Sub"] + row["NII_Sub"]

    insights = []

    # Subscription insight
    if total_sub > 40:
        insights.append("• Very strong subscription demand observed.")
    elif total_sub > 20:
        insights.append("• Moderate subscription demand.")
    else:
        insights.append("• Weak subscription demand.")

    # GMP insight
    if row["GMP_Percentage"] > 15:
        insights.append("• Strong grey market sentiment.")
    elif row["GMP_Percentage"] > 5:
        insights.append("• Mild positive grey market signal.")
    else:
        insights.append("• Weak or neutral grey market signal.")

    # Profitability insight
    if row["Profit_Margin"] > 15:
        insights.append("• Company shows strong profitability.")
    elif row["Profit_Margin"] > 5:
        insights.append("• Moderate profitability levels.")
    else:
        insights.append("• Weak profitability.")

    insights.append(f"• Actual Listing Gain: {row['Listing_Gain_Percentage']}%")
    insights.append(f"• Model Prediction: {prediction_label}")

    for point in insights:
        st.write(point)
