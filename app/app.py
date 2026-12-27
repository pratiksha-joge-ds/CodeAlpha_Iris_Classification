import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.inspection import permutation_importance

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = BASE_DIR / "images"
model_path = BASE_DIR / "models" / "best_iris_model.pkl"
model = joblib.load(model_path)

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f3e8ff, #ede9fe, #faf5ff);
}

h1, h2, h3 {
    color: #5b21b6;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #a855f7) !important;
    color: white !important;
    border-radius: 14px !important;
    border: none !important;
    font-size: 18px !important;
    font-weight: bold !important;
    padding: 12px 25px !important;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6d28d9, #9333ea) !important;
    transform: scale(1.02);
}

.stButton > button:hover {
    background: #6d28d9;
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    padding: 8px;
    border-radius: 12px;
    border: 1px solid #ddd6fe;
}
</style>
""", unsafe_allow_html=True)

# App title
st.markdown("""
<div style="text-align:center; padding:5px 10px;">
    <h1 style="font-size:30px; color:#5b21b6; margin-bottom:0;">
        🌸 Iris Flower Classification
    </h1>
    <p style="font-size:18px; color:#6b21a8;">
        An Intelligent Machine Learning Prediction Dashboard
    </p>
    <p style="color:#7e22ce;">
        Discover the beauty of Iris flowers through Data Science.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("""
<div style="text-align:center; padding:15px;">
    <h2 style="color:#7c3aed;">🌺 Iris Project</h2>
    <p style="color:#6b21a8;">Machine Learning Dashboard</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🧠 Model Details")
st.sidebar.write("**Algorithm:** SVM")
st.sidebar.write("**Dataset:** Iris Flower Dataset")
st.sidebar.write("**Total Samples:** 150")
st.sidebar.write("**Species:** 3")

st.sidebar.markdown("---")

st.sidebar.markdown("### 📏 Input Features")
st.sidebar.write("""
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width
""")

st.sidebar.success("Test Accuracy: 96.67%")

st.divider()

# User inputs
# Main Dashboard Layout

left_col, right_col = st.columns([1, 1.3])

with left_col:
    st.subheader("📏 Flower Measurements")
    st.caption("Enter measurements in centimeters.")

    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.number_input(
            "Sepal Length (cm)", min_value=0.0,
            max_value=10.0, value=5.1
        )
        petal_length = st.number_input(
            "Petal Length (cm)", min_value=0.0,
            max_value=8.0, value=1.4
        )

    with col2:
        sepal_width = st.number_input(
            "Sepal Width (cm)", min_value=0.0,
            max_value=6.0, value=3.5
        )
        petal_width = st.number_input(
            "Petal Width (cm)", min_value=0.0,
            max_value=4.0, value=0.2
        )

    predict_button = st.button(
        "🌸 Predict Iris Species",
        use_container_width=True
    )

with right_col:
    st.subheader("🔍 Prediction Results")

# Prediction 
    if predict_button:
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

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            <div style="background:white; padding:16px; border-radius:18px;
            border:1px solid #c4b5fd; text-align:center;">
                <h3 style="color:#7c3aed;">🌺 Predicted Species</h3>
                <h2 style="color:#4c1d95;">{prediction[0]}</h2>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div style="background:white; padding:12px; border-radius:15px;
            border:1px solid #c4b5fd; text-align:center;">
                <h3 style="color:#7c3aed;">🎯 Confidence Score</h3>
                <h2 style="color:#4c1d95;">{confidence:.2f}%</h2>
            </div>
            """, unsafe_allow_html=True)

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

    
# Iris Flower Gallery
st.divider()
st.header("🌸 Explore Iris Flower Species")

col1, col2, col3 = st.columns(3)

with col1:
    img = Image.open(IMAGE_DIR / "iris_setosa.jpg.jfif")
    img = img.resize((240, 180))
    st.image(img, caption="Iris Setosa", width=250)
    st.markdown("**🌿 Iris Setosa**")
    st.write("Small petals and distinctive flower structure.")

with col2:
    img = Image.open(IMAGE_DIR / "iris_versicolor.jpg.jfif")
    img = img.resize((240, 180))
    st.image(img, caption="Iris Versicolor", width=250)
    st.markdown("**🌿 Iris Versicolor**")
    st.write("Medium-sized petals with moderate dimensions.")

with col3:
    img = Image.open(IMAGE_DIR / "iris_virginica.jpg.jfif")
    img = img.resize((240, 180))
    st.image(img, caption="Iris Virginica", width=250)
    st.markdown("**🌿 Iris Virginica**")
    st.write("Larger petals and sepals compared to other species.")

# Dataset Insights
st.divider()
st.header("📊 Dataset Insights")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🌸 Total Flowers", "150")

with col2:
    st.metric("🌺 Total Species", "3")

with col3:
    st.metric("📏 Input Features", "4")

# Model Performance
st.divider()
st.header("🤖 Model Performance")

iris_df = pd.read_csv(BASE_DIR / "dataset" / "Iris.csv")

X = iris_df.drop(columns=["Id", "Species"])
y = iris_df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

test_accuracy = accuracy_score(
    y_test, model.predict(X_test)
)

cv_scores = cross_val_score(
    model, X, y, cv=5
)

importance = permutation_importance(
    model, X_test, y_test,
    n_repeats=10,
    random_state=42
)

feature_importance = pd.Series(
    importance.importances_mean,
    index=X.columns
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🤖 Best Algorithm", "SVM")

with col2:
    st.metric("🎯 Test Accuracy", f"{test_accuracy * 100:.2f}%")

with col3:
    st.metric("📊 CV Accuracy", f"{np.mean(cv_scores) * 100:.2f}%"
)


# GitHub Repository
st.divider()
st.header("💻 Project Source Code")

st.markdown("""
Explore the complete Iris Flower Classification project,
including dataset analysis, machine learning models,
visualizations and application code.
""")

st.link_button(
    "🌐 View Project on GitHub",
    "https://github.com/pratiksha-joge-ds/CodeAlpha_Iris_Classification",
    use_container_width=True
)

