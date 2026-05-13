import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ─────────────────────────────
# CONFIG
# ─────────────────────────────
st.set_page_config(
    page_title="Real Estate Value Estimator",
    page_icon="🏠",
    layout="wide"
)

# Use the filename you provided in the upload
MODEL_PATH = "linear_regression_model.pkl"

# ─────────────────────────────
# LOAD MODEL
# ─────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None

model = load_model()

# ─────────────────────────────
# UI LAYOUT
# ─────────────────────────────
st.title("🏠 Real Estate Price Predictor")
st.markdown("""
Enter the property details below to estimate the market value based on our high-accuracy regression model.
""")

if model is None:
    st.error(f"Model file '{MODEL_PATH}' not found. Please ensure the .pkl file is in the same directory.")
else:
    # Get features from the model if available to ensure order
    try:
        FEATURES = model.feature_names_in_.tolist()
    except AttributeError:
        # Fallback to the known order from your dataset generation
        FEATURES = [
            "SquareFootage", "NumBedrooms", "NumBathrooms", "YearBuilt", 
            "LotSizeAcres", "LocationScore", "DistanceToCityCenterMiles"
        ]

    col1, col2 = st.columns([2, 1])

    with col1:
        with st.form("property_form"):
            st.subheader("Physical Attributes")
            c1, c2 = st.columns(2)
            with c1:
                sqft = st.number_input("Square Footage", min_value=300, max_value=10000, value=1500, step=50)
                year = st.slider("Year Built", 1900, 2024, 2000)
            with c2:
                beds = st.number_input("Bedrooms", 1, 10, 3)
                baths = st.number_input("Bathrooms", 1, 8, 2)
            
            st.divider()
            st.subheader("Land & Location")
            c3, c4 = st.columns(2)
            with c3:
                lot = st.number_input("Lot Size (Acres)", 0.05, 50.0, 0.25, step=0.05)
                loc_score = st.slider("Location/School Quality Score (1-10)", 1, 10, 5)
            with c4:
                dist = st.number_input("Distance to City Center (Miles)", 0.1, 100.0, 10.0, step=0.5)

            submitted = st.form_submit_button("Calculate Estimated Value")

    with col2:
        st.subheader("Estimation Result")
        if submitted:
            # Prepare input data
            input_dict = {
                "SquareFootage": [sqft],
                "NumBedrooms": [beds],
                "NumBathrooms": [baths],
                "YearBuilt": [year],
                "LotSizeAcres": [lot],
                "LocationScore": [loc_score],
                "DistanceToCityCenterMiles": [dist]
            }
            
            # Convert to DataFrame ensuring the order matches the model's training
            input_df = pd.DataFrame(input_dict)
            input_df = input_df[FEATURES]

            # Predict
            prediction = model.predict(input_df)[0]

            # Display with styling
            st.success("Analysis Complete")
            st.metric(
                label="Estimated Market Price", 
                value=f"${prediction:,.2f}"
            )
            
            # Provide some breakdown/context
            with st.expander("Detailed Specifications"):
                st.write(f"**Price per SqFt:** ${prediction/sqft:,.2f}")
                st.write(f"**Property Age:** {2024 - year} years")
                st.write(f"**Total Features Analyzed:** {len(FEATURES)}")
        else:
            st.info("Awaiting input... Fill out the form and click Calculate.")

st.divider()
st.caption("AI Regression Model • Built with Scikit-Learn and Streamlit")