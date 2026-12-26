
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "best_iris_model.pkl"
model = joblib.load(model_path)

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

# App title
st.title("🌸 Iris Flower Classification")

st.markdown("""
### Machine Learning Prediction System

Predict Iris flower species using a trained Support Vector Machine (SVM) model.
""")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.write("""
**Project:** Iris Flower Classification

**Algorithm:** Support Vector Machine (SVM)

**Dataset:** Iris Flower Dataset

**Features:**
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width
""")

st.sidebar.success("Model Accuracy: 96.67%")

st.divider()

# User inputs
st.subheader("Enter Flower Measurements")

st.caption("Enter realistic flower measurements in centimeters.")

sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    max_value=6.0,
    value=3.5
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    max_value=8.0,
    value=1.4
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    max_value=4.0,
    value=0.2
)

# Prediction
if st.button("Predict Iris Species", key="predict_button"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    confidence = np.max(probabilities) * 100

    species_info = {
        "Iris-setosa": "Setosa has small petals and is easily distinguishable from other Iris species.",
        "Iris-versicolor": "Versicolor has medium-sized petals and moderate flower dimensions.",
        "Iris-virginica": "Virginica generally has larger petals and sepals than other Iris species."
    }

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Predicted Species", prediction[0])

    with col2:
        st.metric("Confidence Score", f"{confidence:.2f}%")

    st.success("Prediction completed successfully!")

    st.markdown("### Species Information")
    st.info(species_info[prediction[0]])

    # Probability chart
    st.markdown("### Species Prediction Probabilities")

    probability_df = pd.DataFrame({
        "Species": model.classes_,
        "Probability (%)": probabilities[0] * 100
    })

    st.bar_chart(
        probability_df,
        x="Species",
        y="Probability (%)"
    )
