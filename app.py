import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("final_xgb_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Smart Premium Predictor", page_icon="💰", layout="centered")

st.title("💰 Smart Premium Predictor")
st.write("Enter complete customer details below to predict their **insurance premium amount**:")

# ---- INPUT FORM ----
with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        dependents = st.number_input("Number of Dependents", 0, 10, 0)
        education = st.selectbox("Education Level", ["High School", "Graduate", "Post Graduate"])
        occupation = st.selectbox("Occupation", ["Salaried", "Self-Employed", "Business", "Other"])
        location = st.selectbox("Location Type", ["Urban", "Semi-Urban", "Rural"])
        policy_type = st.selectbox("Policy Type", ["Basic", "Comprehensive", "Premium"])
        property_type = st.selectbox("Property Type", ["Rented", "Owned", "Company Provided"])

    with col2:
        annual_income = st.number_input("Annual Income (₹)", 10000, 10000000, 500000)
        health_score = st.number_input("Health Score (0–100)", 0, 100, 70)
        credit_score = st.number_input("Credit Score (300–900)", 300, 900, 650)
        vehicle_age = st.number_input("Vehicle Age (Years)", 0, 20, 3)
        previous_claims = st.number_input("Previous Claims (count)", 0, 10, 0)
        insurance_duration = st.number_input("Insurance Duration (Years)", 1, 30, 5)
        customer_feedback = st.selectbox("Customer Feedback", ["Poor", "Average", "Good"])
        smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
        exercise_frequency = st.selectbox("Exercise Frequency", ["None", "Rare", "Moderate", "Regular"])
        policy_start_year = st.number_input("Policy Start Year", 2015, 2025, 2022)
        policy_start_month = st.number_input("Policy Start Month", 1, 12, 5)

    submitted = st.form_submit_button("💡 Predict Premium")

# ---- PREDICTION ----
if submitted:
    # Map categorical values to numeric (based on your training encodings)
    gender_map = {"Male": 0, "Female": 1}
    marital_map = {"Single": 0, "Married": 1, "Divorced": 2}
    education_map = {"High School": 0, "Graduate": 1, "Post Graduate": 2}
    occupation_map = {"Salaried": 0, "Self-Employed": 1, "Business": 2, "Other": 3}
    location_map = {"Urban": 0, "Semi-Urban": 1, "Rural": 2}
    policy_map = {"Basic": 0, "Comprehensive": 1, "Premium": 2}
    feedback_map = {"Poor": 0, "Average": 1, "Good": 2}
    property_map = {"Rented": 0, "Owned": 1, "Company Provided": 2}
    smoking_map = {"No": 0, "Yes": 1}
    exercise_map = {"None": 0, "Rare": 1, "Moderate": 2, "Regular": 3}

    # Create DataFrame with all required features
    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender_map[gender],
        "Annual Income": annual_income,
        "Marital Status": marital_map[marital_status],
        "Number of Dependents": dependents,
        "Education Level": education_map[education],
        "Occupation": occupation_map[occupation],
        "Health Score": health_score,
        "Location": location_map[location],
        "Policy Type": policy_map[policy_type],
        "Previous Claims": previous_claims,
        "Vehicle Age": vehicle_age,
        "Credit Score": credit_score,
        "Insurance Duration": insurance_duration,
        "Customer Feedback": feedback_map[customer_feedback],
        "Smoking Status": smoking_map[smoking_status],
        "Exercise Frequency": exercise_map[exercise_frequency],
        "Property Type": property_map[property_type],
        "policy_start_year": policy_start_year,
        "policy_start_month": policy_start_month
    }])
        # --- FIX STARTS HERE ---
    # Match the 20 features used during training
    numeric_cols = [
        "Age", "Gender", "Annual Income", "Marital Status", "Number of Dependents",
        "Education Level", "Occupation", "Health Score", "Location", "Policy Type",
        "Previous Claims", "Vehicle Age", "Credit Score", "Insurance Duration",
        "Customer Feedback", "Smoking Status", "Exercise Frequency", "Property Type",
        "policy_start_year", "policy_start_month"
    ]

    # Keep only the columns that the model expects
    input_data = input_data[numeric_cols]

    # Apply the same StandardScaler used in training
        # --- FIX STARTS HERE ---
    # Columns scaler was trained on (18 features)
    scaled_features = [
        "Age", "Gender", "Annual Income", "Marital Status", "Number of Dependents",
        "Education Level", "Occupation", "Health Score", "Location", "Policy Type",
        "Previous Claims", "Vehicle Age", "Credit Score", "Insurance Duration",
        "Customer Feedback", "Smoking Status", "Exercise Frequency", "Property Type"
    ]

    # Columns added later (not scaled)
    unscaled_features = ["policy_start_year", "policy_start_month"]

    # Scale only the known columns
    input_data[scaled_features] = scaler.transform(input_data[scaled_features])

    # Combine all 20 columns in correct order for the model
    final_features = scaled_features + unscaled_features
    input_data = input_data[final_features]
    # --- FIX ENDS HERE ---

    # Predict the premium
    prediction = model.predict(input_data)[0]
    st.success(f"🏆 Predicted Premium Amount: ₹ {prediction:,.2f}")
