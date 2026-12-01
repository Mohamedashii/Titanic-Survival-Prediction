
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("titanic_model.pkl")

model = load_model()

# Website title
st.title("🚢 Titanic Survival Prediction")

st.write(
    "Predict passenger survival using Machine Learning."
)

st.divider()

# Passenger inputs
st.subheader("Enter Passenger Details")

pclass = st.selectbox(
    "Passenger Class", [1, 2, 3]
)

sex = st.selectbox(
    "Gender", ["Male", "Female"]
)

age = st.slider(
    "Age", 1, 80, 25
)

sibsp = st.number_input(
    "Siblings / Spouses", 0, 10, 0
)

parch = st.number_input(
    "Parents / Children", 0, 10, 0
)

fare = st.number_input(
    "Ticket Fare", min_value=0.0, value=30.0
)

# Prediction
if st.button("Predict Survival"):

    sex_value = 0 if sex == "Male" else 1

    input_data = pd.DataFrame([[
        pclass, sex_value, age,
        sibsp, parch, fare
    ]], columns=[
        "pclass", "sex", "age",
        "sibsp", "parch", "fare"
    ])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Passenger is predicted to survive!")
    else:
        st.error("Passenger is predicted not to survive.")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        survival_probability = probabilities[
            list(model.classes_).index(1)
        ]

        st.metric(
            "Survival Probability",
            f"{survival_probability * 100:.2f}%"
        )

st.divider()

st.caption("Developed using Python, Scikit-learn and Streamlit.")
