import streamlit as st
import pandas as pd
import joblib

# 1. Load the trained model and encoders
model = joblib.load('churn_model.pkl')
le_gender = joblib.load('le_gender.pkl')
le_contract = joblib.load('le_contract.pkl')

# 2. App Title and Description
st.title("📊 Customer Churn Predictor")
st.write("Enter customer details below to predict if they will cancel their subscription.")

# 3. Create Input Fields for the User
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    tenure = st.slider("Tenure (Months with company)", 0, 72, 12)

with col2:
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
    # Estimate total charges based on tenure if not known
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=monthly_charges * tenure)

# 4. Process the Input
if st.button("Predict Churn"):
    # Convert user input to the format the model expects
    gender_encoded = le_gender.transform([gender])[0]
    contract_encoded = le_contract.transform([contract])[0]
    
    # Create a dataframe for the model
    input_data = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'gender': [gender_encoded],
        'Contract': [contract_encoded]
    })
    
    # Make Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] # Probability of Churning (Class 1)

    # 5. Show Results
    st.markdown("---")
    if prediction == "Yes":
        st.error(f"🚨 High Risk! This customer is likely to CHURN. (Probability: {probability:.2%})")
        st.write("Recommendation: Offer a discount or long-term contract immediately.")
    else:
        st.success(f"✅ Safe. This customer is likely to STAY. (Probability: {probability:.2%})")