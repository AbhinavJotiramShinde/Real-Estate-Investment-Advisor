import streamlit as st
import joblib
import numpy as np
import pandas as pd

# -----------------------------
# Load Models & Engineering Files
# -----------------------------
clf_model = joblib.load("best_classification_model.pkl")
reg_model = joblib.load("best_regression_model.pkl")

city_freq_map = joblib.load("city_freq_map.pkl")
locality_freq_map = joblib.load("locality_freq_map.pkl")
amenities_list = joblib.load("amenities_list.pkl")
ohe_categories = joblib.load("ohe_categories.pkl")   # dict of category lists

# -----------------------------
# Preprocessing Function
# -----------------------------
def preprocess_user_input(user_df):

    # ---- Numeric Feature Engineering ----
    user_df["Age_of_Property"] = 2025 - user_df["Year_Built"]
    user_df["Future_Price_5Y"] = np.nan  # Not used for prediction
    user_df["Good_Investment"] = np.nan  # Target (for clf)

    # ---- Frequency Encoding ----
    user_df["City_freq"] = user_df["City"].map(city_freq_map).fillna(0)
    user_df["Locality_freq"] = user_df["Locality"].map(locality_freq_map).fillna(0)

    # ---- Binary Mappings ----
    user_df["Parking_Space"] = user_df["Parking_Space"].map({"Yes": 1, "No": 0})
    user_df["Security"] = user_df["Security"].map({"Yes": 1, "No": 0})

    # ---- Furnished ----
    furn_map = {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
    user_df["Furnished_Status"] = user_df["Furnished_Status"].map(furn_map)

    # ---- PTA ----
    pta_map = {"Low": 0, "Medium": 1, "High": 2}
    user_df["Public_Transport_Accessibility"] = user_df["Public_Transport_Accessibility"].map(pta_map)

    # ---- Amenity One-Hots ----
    for amen in amenities_list:
        col_name = f"Amenity__{amen.replace(' ', '_')}"
        user_df[col_name] = 1 if amen in user_df["Amenities"][0] else 0

    # ---- One-hot encoding (use saved categories) ----
    for col, categories in ohe_categories.items():
        for cat in categories:
            new_col = f"{col}_{cat}"
            user_df[new_col] = (user_df[col] == cat).astype(int)

    # Drop original categorical fields
    drop_cols = [
        "City", "Locality", "Amenities",
        "Property_Type", "Facing", "Owner_Type",
        "Availability_Status", "State"
    ]
    user_df = user_df.drop(columns=drop_cols)

    return user_df


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🏠 Real Estate Investment Advisor")
st.write("Enter property details and get AI-powered investment insights.")

st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    city = st.text_input("City (as in dataset)")
    locality = st.text_input("Locality (as in dataset)")
    bhk = st.number_input("BHK", 1, 10)
    size_sqft = st.number_input("Size (sqft)", 200, 10000)
    year_built = st.number_input("Year Built", 1950, 2025, 2015)

with col2:
    property_type = st.selectbox("Property Type", ohe_categories["Property_Type"])
    facing = st.selectbox("Facing", ohe_categories["Facing"])
    availability = st.selectbox("Availability Status", ohe_categories["Availability_Status"])
    owner_type = st.selectbox("Owner Type", ohe_categories["Owner_Type"])
    state = st.selectbox("State", ohe_categories["State"])

parking = st.radio("Parking Space", ["Yes", "No"])
security = st.radio("Security", ["Yes", "No"])
furnished = st.selectbox("Furnished Status", ["Unfurnished", "Semi-furnished", "Furnished"])
pta = st.selectbox("Public Transport Accessibility", ["Low", "Medium", "High"])

user_amenities = st.multiselect("Select Amenities", amenities_list)

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict"):

    user_df = pd.DataFrame([{
        "City": city,
        "Locality": locality,
        "BHK": bhk,
        "Size_in_SqFt": size_sqft,
        "Year_Built": year_built,
        "Parking_Space": parking,
        "Security": security,
        "Furnished_Status": furnished,
        "Public_Transport_Accessibility": pta,
        "Amenities": user_amenities,
        "Property_Type": property_type,
        "Facing": facing,
        "Owner_Type": owner_type,
        "Availability_Status": availability,
        "State": state,
    }])

    X = preprocess_user_input(user_df)

    # Align columns with training model
    missing_cols = set(clf_model.feature_names_in_) - set(X.columns)
    for col in missing_cols:
        X[col] = 0

    X = X[clf_model.feature_names_in_]  # same order

    # Predict
    invest_pred = clf_model.predict(X)[0]
    price_pred = reg_model.predict(X)[0]

    st.subheader("📊 Results")

    if invest_pred == 1:
        st.success("✔ This is a GOOD investment.")
    else:
        st.warning("✖ This MAY NOT be a good investment.")

    st.info(f"💰 **Estimated Price After 5 Years:** ₹ {price_pred:,.2f} Lakhs")

