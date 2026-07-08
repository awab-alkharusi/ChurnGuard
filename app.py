import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="ChurnGuard",
    page_icon="https://www.google.com/url?sa=t&source=web&rct=j&url=https%3A%2F%2Fwww.amazon.com%2FCapacity-Shopping-Cart-Groceries-Transport%2Fdp%2FB0B574RF2D&ved=0CBYQjRxqFwoTCMjlioflwZUDFQAAAAAdAAAAABA5&opi=89978449",
    layout="wide"
)

# Load models and features
@st.cache_resource
def load_models():
    with open("model/churn_model_lr.pkl", "rb") as f:
        lr = pickle.load(f)
    with open("model/churn_model_rf.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("model/features.pkl", "rb") as f:
        features = pickle.load(f)
    return lr, rf, features

lr_model, rf_model, features = load_models()

st.title("ChurnGuard — Customer Churn Prediction")
st.markdown("Predict whether a telecom customer is likely to churn using machine learning.")
st.divider()

# Sidebar - Model info
st.sidebar.header("Model Performance")
st.sidebar.metric("Logistic Regression", "81.7%", "accuracy")
st.sidebar.metric("Random Forest", "79.6%", "accuracy")
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** IBM Telco Customer Churn")
st.sidebar.markdown("**Records:** 7,043 customers")
st.sidebar.markdown("**Features:** 20 customer attributes")

# Main area - two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer Profile")
    
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["No", "Yes"])
    dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col2:
    st.subheader("Services and Billing")
    
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0)
    total = st.number_input("Total Charges ($)", 0.0, 10000.0, 800.0)

st.divider()

# Prediction
if st.button("Predict Churn Risk", type="primary"):
    
    # Build input dict matching training encoding
    gender_val = 0 if gender == "Female" else 1
    senior_val = 1 if senior == "Yes" else 0
    partner_val = 1 if partner == "Yes" else 0
    dependents_val = 1 if dependents == "Yes" else 0
    phone_val = 1 if phone_service == "Yes" else 0
    paperless_val = 1 if paperless == "Yes" else 0

    multi_map = {"No phone service": 0, "No": 1, "Yes": 2}
    internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
    three_map = {"No internet service": 0, "No": 1, "Yes": 2}
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    payment_map = {
        "Bank transfer (automatic)": 0,
        "Credit card (automatic)": 1,
        "Electronic check": 2,
        "Mailed check": 3
    }

    input_data = {
        "gender": gender_val,
        "SeniorCitizen": senior_val,
        "Partner": partner_val,
        "Dependents": dependents_val,
        "tenure": tenure,
        "PhoneService": phone_val,
        "MultipleLines": multi_map[multiple_lines],
        "InternetService": internet_map[internet_service],
        "OnlineSecurity": three_map[online_security],
        "OnlineBackup": three_map[online_backup],
        "DeviceProtection": three_map[device_protection],
        "TechSupport": three_map[tech_support],
        "StreamingTV": three_map[streaming_tv],
        "StreamingMovies": three_map[streaming_movies],
        "Contract": contract_map[contract],
        "PaperlessBilling": paperless_val,
        "PaymentMethod": payment_map[payment],
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    input_df = pd.DataFrame([input_data])

    lr_prob = lr_model.predict_proba(input_df)[0][1]
    rf_prob = rf_model.predict_proba(input_df)[0][1]
    avg_prob = (lr_prob + rf_prob) / 2

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Logistic Regression", f"{lr_prob:.1%}")
    col_b.metric("Random Forest", f"{rf_prob:.1%}")
    col_c.metric("Ensemble Average", f"{avg_prob:.1%}")

    if avg_prob > 0.6:
        st.error(f"High churn risk ({avg_prob:.1%}) — this customer is likely to leave.")
    elif avg_prob > 0.3:
        st.warning(f"Medium churn risk ({avg_prob:.1%}) — monitor this customer.")
    else:
        st.success(f"Low churn risk ({avg_prob:.1%}) — this customer is likely to stay.")

    # Feature importance chart
    st.subheader("Top Factors Driving This Prediction")
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({
        "feature": features,
        "importance": importances
    }).sort_values("importance", ascending=False).head(10)

    fig = px.bar(
        feat_df,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Reds"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("Model trained on IBM Telco Customer Churn dataset | Logistic Regression + Random Forest ensemble")