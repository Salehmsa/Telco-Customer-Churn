import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Churn Prediction", page_icon="📊", layout="wide")

model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("📊 Customer Churn Prediction")
st.markdown("Predict whether a telecom customer is likely to leave using machine learning.")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Demographics")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

with col2:
    st.subheader("📡 Services")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

with col3:
    st.subheader("💳 Billing & Contract")
    tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=50.0, step=0.5)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    total_charges = round(monthly_charges * max(tenure, 1), 2)
    st.metric("Estimated Total Charges", f"${total_charges:,.2f}")

st.divider()

_, btn_col, _ = st.columns([1, 1, 1])
with btn_col:
    predict_clicked = st.button("🔍 Predict Churn", use_container_width=True, type="primary")

if predict_clicked:
    raw = pd.DataFrame({
        "gender": [gender], "SeniorCitizen": [senior],
        "Partner": [partner], "Dependents": [dependents],
        "tenure": [tenure], "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines], "InternetService": [internet_service],
        "OnlineSecurity": [online_security], "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection], "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv], "StreamingMovies": [streaming_movies],
        "Contract": [contract], "PaperlessBilling": [paperless],
        "PaymentMethod": [payment], "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    raw["AvgMonthlySpend"] = raw["TotalCharges"] / (raw["tenure"] + 1)
    raw["HighRisk"] = (
        (raw["Contract"] == "Month-to-month") & (raw["MonthlyCharges"] > 70)
    ).astype(int)

    encoded = pd.get_dummies(raw, drop_first=True)
    encoded = encoded.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(encoded)[0]
    probability = model.predict_proba(encoded)[0]

    churn_prob = probability[1]
    stay_prob = probability[0]

    st.divider()

    r1, r2, r3 = st.columns([1, 2, 1])

    with r2:
        if prediction == 1:
            st.error(f"⚠️ Customer is likely to **CHURN**")
        else:
            st.success(f"✅ Customer is likely to **STAY**")

        st.markdown("#### Churn Probability")
        st.progress(float(churn_prob))

        m1, m2 = st.columns(2)
        m1.metric("Churn Risk", f"{churn_prob:.1%}")
        m2.metric("Stay Confidence", f"{stay_prob:.1%}")

        if churn_prob > 0.7:
            st.warning("🔴 **High Risk** — Consider offering retention incentives (discounts, upgrades, dedicated support).")
        elif churn_prob > 0.4:
            st.info("🟡 **Medium Risk** — Monitor this customer and consider proactive outreach.")
        else:
            st.info("🟢 **Low Risk** — Customer appears satisfied with current services.")
