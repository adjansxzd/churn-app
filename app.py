import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", page_icon="📱")

st.markdown("""
<style>
div.stButton > button {
padding: 0.6rem 2rem;
border-radius: 12px;
border: none;
background: linear-gradient(90deg, #B5651D, #D08A3C);
color: white;
font-weight: 600;
font-size: 1.05rem;
transition: transform 0.15s, box-shadow 0.15s;
}
div.stButton > button:hover {
transform: translateY(-2px);
box-shadow: 0 6px 20px rgba(181, 101, 29, 0.35);
color: white;
}
div.stButton > button:active, div.stButton > button:focus {
color: white;
}
</style>
""", unsafe_allow_html=True)

# Load the saved model (scaler + KNN in one Pipeline), trained in our notebook
model = joblib.load("model.joblib")

with st.sidebar:
    st.header("About the model")
    st.write("Model: K-Nearest Neighbours (k = 5)")
    st.write("Test F1-score: 0.81")
    st.write("Test recall: 0.80")
    st.write("Limitation: the model can miss customers who leave without complaining.")
    st.divider()
    st.write("Team 3: Kulmuratova Albina, Alzhanov Adilzhan")

st.title("Telecom Customer Churn Predictor")
st.write(
    "This app predicts whether a customer of a telecom company is likely to leave (churn). "
    "It uses our K-Nearest Neighbours model trained on the Iranian Churn Dataset (UCI)."
)
st.divider()

st.subheader("Customer details")
col1, col2 = st.columns(2)

with col1:
    complains = st.selectbox("Filed a complaint?", ["No", "Yes"])
    status = st.selectbox("Account status", ["Active", "Inactive"])
    tariff = st.selectbox("Tariff plan", ["Pay as you go", "Contractual"])
    age_group = st.slider("Age group (1 = youngest, 5 = oldest)", 1, 5, 3)
    charge_amount = st.slider("Charge amount (0 = lowest, 10 = highest)", 0, 10, 1)
    subscription_length = st.number_input("Subscription length (months)", 1, 60, 32)

with col2:
    call_failure = st.number_input("Call failures", 0, 50, 7)
    seconds_of_use = st.number_input("Seconds of use", 0, 20000, 4500)
    frequency_of_use = st.number_input("Number of calls", 0, 300, 70)
    frequency_of_sms = st.number_input("Number of SMS", 0, 600, 70)
    distinct_numbers = st.number_input("Distinct numbers called", 0, 100, 23)
    customer_value = st.number_input("Customer value", 0.0, 2500.0, 470.0)

if st.button("Predict"):
    # Same encoding as in our notebook: Yes/Inactive/Contractual = 1, otherwise 0
    complains_value = 1 if complains == "Yes" else 0
    status_value = 1 if status == "Inactive" else 0
    tariff_value = 1 if tariff == "Contractual" else 0

    # Column names and order must match the training data exactly (incl. double spaces)
    X = pd.DataFrame([{
        "Call  Failure": call_failure,
        "Complains": complains_value,
        "Subscription  Length": subscription_length,
        "Charge  Amount": charge_amount,
        "Seconds of Use": seconds_of_use,
        "Frequency of use": frequency_of_use,
        "Frequency of SMS": frequency_of_sms,
        "Distinct Called Numbers": distinct_numbers,
        "Age Group": age_group,
        "Tariff Plan": tariff_value,
        "Status": status_value,
        "Customer Value": customer_value,
        "Complain & Inactive": int(complains_value == 1 and status_value == 1),
    }])

    prediction = model.predict(X)[0]
    share_left = model.predict_proba(X)[0][1]  # share of the 5 most similar customers who left

    st.divider()
    if prediction == 1:
        st.error("Prediction: this customer is LIKELY TO LEAVE")
    else:
        st.success("Prediction: this customer is LIKELY TO STAY")
    st.metric("Churn probability", f"{round(share_left * 100)}%")
    st.write(f"{round(share_left * 5)} of the 5 most similar customers in our data left the company.")
