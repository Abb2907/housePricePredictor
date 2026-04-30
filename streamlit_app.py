"""
Step 6: Streamlit UI (alternative simpler frontend).
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import joblib
import numpy as np

# Load model and features
model = joblib.load("models/model.pkl")
feature_cols = joblib.load("models/features.pkl")

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")
st.write("Enter house details below to get a predicted price.")

# Create input form
col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", min_value=500, max_value=20000, value=5000)
    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
    stories = st.slider("Stories", 1, 4, 2)
    parking = st.slider("Parking Spots", 0, 5, 2)
    furnishing = st.selectbox("Furnishing", ["Furnished", "Semi-Furnished", "Unfurnished"])

with col2:
    mainroad = st.selectbox("On Main Road?", ["Yes", "No"])
    guestroom = st.selectbox("Guest Room?", ["No", "Yes"])
    basement = st.selectbox("Basement?", ["No", "Yes"])
    hotwaterheating = st.selectbox("Hot Water Heating?", ["No", "Yes"])
    airconditioning = st.selectbox("Air Conditioning?", ["Yes", "No"])
    prefarea = st.selectbox("Preferred Area?", ["Yes", "No"])

# Map inputs to numeric
furnishing_map = {"Furnished": 2, "Semi-Furnished": 1, "Unfurnished": 0}
yes_no = {"Yes": 1, "No": 0}

features = [
    area, bedrooms, bathrooms, stories,
    yes_no[mainroad], yes_no[guestroom], yes_no[basement],
    yes_no[hotwaterheating], yes_no[airconditioning],
    parking, yes_no[prefarea], furnishing_map[furnishing]
]

if st.button("🔮 Predict Price", type="primary"):
    prediction = model.predict([features])[0]
    st.success(f"### Estimated Price: **${prediction:,.0f}**")
    st.balloons()
