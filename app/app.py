import base64
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

st.set_page_config(page_title="Iris Flower Classification", page_icon="🌸", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = BASE_DIR / "images"
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
NAMES = dict(zip(FEATURES, ["Sepal length", "Sepal width", "Petal length", "Petal width"]))
COLORS = ["#D978C6", "#7138C8", "#9B8AE8"]

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "models" / "best_iris_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "dataset" / "Iris.csv")


@st.cache_data
def evaluate():
    """Evaluate the saved model with the same split and seeds as the notebook."""
    data = load_data()
    X, y = data[FEATURES], data["Species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    predicted = model.predict(X_test)
    # cross_val_score fits copies, so the saved model is never changed
    cv = cross_val_score(model, X_train, y_train,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
    importance = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, scoring="accuracy")
    return (accuracy_score(y_test, predicted), cv.mean(),
            importance.importances_mean.tolist(),
            confusion_matrix(y_test, predicted, labels=model.classes_).tolist(),
            len(X_train), len(X_test))


@st.cache_data
def image_uri(name):
    encoded = base64.b64encode((IMAGE_DIR / name).read_bytes()).decode()
    return f"data:image/jpeg;base64,{encoded}"


def short(species):
    return species.replace("Iris-", "").title()


def section(anchor, title):
    st.markdown(f'<div id="{anchor}" class="anchor"></div>\n\n## {title}', unsafe_allow_html=True)


def table(frame):
    st.markdown(f'<div class="scroll">{frame.to_html(index=False, border=0)}</div>',
                unsafe_allow_html=True)


def show_chart(chart, height=260):
   def show_chart(chart, height=260):
    chart = chart.properties(
        height=height,
        background="#FFFFFF"
    )
    chart = (
        chart
        .configure(padding={
            "top": 14,
            "bottom": 14,
            "left": 14,
            "right": 14
        })
        .configure_axis(
            labelColor="#32145B",
            titleColor="#32145B",
            gridColor="#EFE6FF"
        )
        .configure_legend(
            labelColor="#32145B",
            titleColor="#32145B",
            orient="bottom"
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, theme=None, width="stretch")


model = load_model()
df = load_data()
test_acc, cv_acc, importance, matrix, n_train, n_test = evaluate()
counts = df["Species"].value_counts().reindex(model.classes_)
photos = {s: f"iris_{short(s).lower()}.jpg.jfif" for s in model.classes_}

st.markdown("""<style>
.stApp {background:linear-gradient(160deg,#F6F0FF,#FCF4FC); color:#32145B;}
.block-container {max-width:1250px; padding-top:3.5rem;}
header[data-testid="stHeader"] {background:transparent;}
.stApp h2,.stApp h3 {color:#32145B; font-family:Georgia,serif;}
.stApp h2 {font-size:1.55rem; margin-top:.6rem;}
.anchor {scroll-margin-top:4rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#32145B,#1D0A38);}
[data-testid="stSidebar"] * {color:#E9D9FF;}
.brand {text-align:center;}
.brand img {width:120px; height:120px; border-radius:50%; object-fit:cover; border:3px solid #E9D9FF;}
.brand b {display:block; font:700 1.5rem Georgia,serif; color:#FFF; margin-top:.6rem;}
.nav a {
    display: block;
    padding: .7rem 1rem;
    margin: .3rem 0;
    border-radius: 12px;
    text-decoration: none;
    color: #FFFFFF !important;
    font-weight: 600;
    background: transparent;
    transition: .2s;
}

.nav a:link,
.nav a:visited {
    color: #FFFFFF !important;
}

.nav a:hover,
.nav a:active {
    background: #9B6AE6;
    color: #FFFFFF !important;
    transform: translateX(4px);
}
.hero {border-radius:24px; padding:3.5rem 2.5rem; background-size:cover; background-position:center 40%; box-shadow:0 14px 35px #32145B40;}
.hero h1 {font:700 clamp(1.8rem,4vw,3.2rem) Georgia,serif; color:#FFF; padding:0;}
.hero p {color:#F8E5F7; font-size:1.1rem; font-style:italic; margin:.5rem 0 0;}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:1rem; margin:1rem 0;}
.card {background:linear-gradient(135deg,#FFF,#E9D9FF); border-radius:18px; padding:1.1rem 1.3rem; box-shadow:0 6px 18px #32145B1A; transition:.2s;}
.card:hover {transform:translateY(-3px); box-shadow:0 10px 24px #32145B33;}
.card strong {display:block; font-size:1.9rem;}
.card small {color:#5B3D85;}
.flower {padding:0; overflow:hidden; height:100%;}
.flower img {width:100%; aspect-ratio:4/3; object-fit:cover;}
.flower div {padding:1rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;}
[data-testid="stWidgetLabel"] p {color:#32145B; font-weight:600;}
[data-testid="stNumberInput"] input {background:#FFF; color:#32145B;}
[data-testid="stNumberInput"] button {background:#E9D9FF; color:#32145B;}
.stButton button {background:linear-gradient(90deg,#32145B,#7138C8); border:0; border-radius:12px; min-height:3rem;}
.stButton button p {color:#FFF; font-weight:700;}
.result {background:#EAF8EE; border:1px solid #8DCB9B; border-radius:16px; padding:1rem 1.2rem; color:#174D27;}
.result strong {display:block; font-size:1.8rem;}
.scroll {overflow-x:auto; margin-bottom:1rem;}
.scroll table {width:100%; background:#FFF; border-collapse:collapse; color:#32145B;}
.scroll th,.scroll td {padding:.55rem .8rem; border-bottom:1px solid #E9D9FF; text-align:left !important;}
</style>""", unsafe_allow_html=True)

# Sidebar
links = [("overview", "🏠 Overview"), ("predict", "✨ Make Prediction"),
         ("data", "📊 Dataset Insights"), ("performance", "🏆 Model Performance"),
         ("about", "ℹ️ About")]
nav = "".join(f'<a href="#{a}" target="_self">{t}</a>' for a, t in links)
st.sidebar.markdown(
    f'<div class="brand"><img src="{image_uri(photos["Iris-setosa"])}" alt="Iris setosa">'
    f'<b>Iris Classifier</b>Predict. Explore. Learn.</div><hr><div class="nav">{nav}</div>',
    unsafe_allow_html=True)

# Hero and metric cards
st.markdown(
    '<div id="overview" class="anchor"></div>'
    '<div class="hero" style="background-image:linear-gradient(90deg,#32145BF5 25%,#7138C855),'
    f'url({image_uri(photos["Iris-versicolor"])})"><h1>Iris Flower Classification</h1>'
    '<p>Identify the Species of Iris Flower using Machine Learning</p></div>',
    unsafe_allow_html=True)
cards = [("🎯 Model accuracy", f"{test_acc:.2%}", f"On {n_test} test samples"),
         ("🌸 Total samples", len(df), "Iris.csv"),
         ("🌺 Species", len(counts), ", ".join(map(short, counts.index))),
         ("🧠 Selected model", "SVM", "RBF kernel with standard scaling")]
st.markdown('<div class="cards">' + "".join(
    f'<div class="card">{a}<strong>{b}</strong><small>{c}</small></div>' for a, b, c in cards)
    + "</div>", unsafe_allow_html=True)

# Prediction studio
# Prediction studio
section("predict", "Prediction Studio")

left, right = st.columns([1.2, 1], gap="large")

with left:
    with st.container(border=True):
        a, b = st.columns(2)

        sepal_length = a.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
        sepal_width = b.number_input("Sepal Width (cm)", 0.0, 6.0, 3.5)
        petal_length = a.number_input("Petal Length (cm)", 0.0, 8.0, 1.4)
        petal_width = b.number_input("Petal Width (cm)", 0.0, 4.0, 0.2)

        clicked = st.button("🔍 Predict Species", width="stretch")

with right:
    if not clicked:
        st.info("Enter the four measurements, then select Predict Species.")

    else:
        values = [sepal_length, sepal_width, petal_length, petal_width]
        input_data = np.array([values])

        prediction = model.predict(input_data)[0]
        probs = model.predict_proba(input_data)[0]

        chosen = probs[list(model.classes_).index(prediction)]

        st.markdown(
            f'<div class="result">✅ Predicted species'
            f'<strong>{short(prediction)}</strong>'
            f'Model probability: {chosen:.2%}</div>',
            unsafe_allow_html=True
        )

        outside = [
            NAMES[f] for f, v in zip(FEATURES, values)
            if not df[f].min() <= v <= df[f].max()
        ]

        if outside:
            st.warning(
                f"Outside the dataset's range: {', '.join(outside)}. "
                "This result may be unreliable."
            )

        if prediction != model.classes_[probs.argmax()]:
            st.warning(
                "This is a borderline flower: the SVM's decision and its "
                "highest probability point to different species."
            )

        st.markdown("**Prediction probabilities**")

        frame = pd.DataFrame({
            "Species": [short(s) for s in model.classes_],
            "Probability": probs
        })

        prob_chart = alt.Chart(frame).mark_arc(
            innerRadius=65,
            outerRadius=120
        ).encode(
            theta=alt.Theta("Probability:Q", stack=True),
            color=alt.Color(
                "Species:N",
                scale=alt.Scale(
                    domain=["Setosa", "Versicolor", "Virginica"],
                    range=COLORS
                ),
                legend=alt.Legend(title="Iris Species", orient="bottom")
            ),
            tooltip=[
                alt.Tooltip("Species:N"),
                alt.Tooltip("Probability:Q", format=".2%")
            ]
        )

        st.altair_chart(
            prob_chart,
            width="stretch",
            theme=None
        )

        table(frame.assign(
            Probability=frame.Probability.map("{:.2%}".format)
        ))

# Gallery
section("gallery", "Iris Flower Gallery")
about = {
    "Iris-setosa": "Bristle-pointed iris. Its true petals are tiny and bristle-like, "
                   "while the three outer sepals are large and showy.",
    "Iris-versicolor": "Northern blue flag, a wetland iris of eastern North America. "
                       "Its sepals often have a greenish-yellow patch at the base.",
    "Iris-virginica": "Southern blue flag, a wetland iris of the eastern United States. "
                      "Its sepals usually carry a hairy yellow patch.",
}
for column, species in zip(st.columns(3), model.classes_):
    column.markdown(
        f'<div class="card flower"><img src="{image_uri(photos[species])}" alt="{species}">'
        f'<div><h3>Iris {short(species)}</h3>{about[species]}</div></div>', unsafe_allow_html=True)

# Dataset insights
section("data", "Dataset Insights")
missing = int(df.isna().sum().sum())
duplicates = int(df.drop(columns="Id").duplicated().sum())
st.markdown(f"**{len(df)}** records, **{len(FEATURES)}** input features, **{missing}** missing values "
            f"and **{duplicates}** repeated rows (ignoring the Id column).")
a, b = st.columns(2)
with a:
    st.markdown("**Species distribution**")
    dist = pd.DataFrame({"Species": [short(s) for s in counts.index], "Samples": counts.values})
    show_chart(alt.Chart(dist).mark_bar(cornerRadiusEnd=6, color="#7138C8").encode(
        x=alt.X("Species:N", axis=alt.Axis(labelAngle=0)), y="Samples:Q", tooltip=["Species", "Samples"]))
with b:
    st.markdown("**Petal measurements (cm)**")
    show_chart(alt.Chart(df.assign(Species=df.Species.map(short))).mark_circle(size=60).encode(
        x=alt.X("PetalLengthCm:Q", title="Petal length"),
        y=alt.Y("PetalWidthCm:Q", title="Petal width"),
        color=alt.Color("Species:N", scale=alt.Scale(range=COLORS))))
st.markdown("**Feature statistics (cm)**")
stats = df[FEATURES].agg(["mean", "std", "min", "max"]).T.round(2)
table(stats.rename(index=NAMES).rename_axis("Feature").reset_index())

# Model performance
section("performance", "Model Performance")
a, b = st.columns(2)
with a:
    table(pd.DataFrame({
        "Measure": ["Test accuracy", "5-fold CV accuracy (training set)", "Train/test split"],
        "Value": [f"{test_acc:.2%}", f"{cv_acc:.2%}",
                  f"{n_train}/{n_test} ({n_train / len(df):.0%}/{n_test / len(df):.0%})"]}))
    st.markdown("**Confusion matrix on the test set** (rows are actual species)")
    cm = pd.DataFrame(matrix, columns=[short(s) for s in model.classes_])
    cm.insert(0, "Actual", [short(s) for s in model.classes_])
    table(cm)
with b:
    st.markdown("**Permutation feature importance** (mean drop in test accuracy)")
    imp = pd.DataFrame({"Feature": list(NAMES.values()), "Importance": importance})
    base = alt.Chart(imp).encode(y=alt.Y("Feature:N", sort="-x", title=None),
                                 x=alt.X("Importance:Q", scale=alt.Scale(domain=[0, max(importance) * 1.25])))
    show_chart(base.mark_bar(color="#7138C8", cornerRadiusEnd=6)
               + base.mark_text(align="left", dx=5, color="#32145B").encode(
                   text=alt.Text("Importance:Q", format=".4f")))

# Recorded results from notebooks/iris_classification.ipynb (not recalculated here)
st.markdown("**Model comparison recorded in the project notebook**")
table(pd.DataFrame({
    "Model": ["SVM (deployed)", "Logistic Regression", "KNN", "Decision Tree", "Random Forest"],
    "Test accuracy": ["96.67%", "93.33%", "93.33%", "93.33%", "90.00%"],
    "CV accuracy": ["96.67%", "95.83%", "95.83%", "95.00%", "95.00%"]}))
st.caption("A GridSearchCV-tuned SVM reached 97.50% in cross-validation but 93.33% on the test set. "
           "It is not the saved model used here.")

# About
section("about", "About")
st.write("This CodeAlpha project classifies Iris flowers from four measurements using a "
         "Support Vector Machine. Built with Python, scikit-learn and Streamlit.")
st.link_button("View Project on GitHub",
               "https://github.com/pratiksha-joge-ds/CodeAlpha_Iris_Classification") 
st.markdown("""
<div style="
    text-align: center;
    padding: 18px;
    margin-top: 20px;
    color: #76549B;
    font-size: 13px;
">
    <strong style="font-size: 16px; color: #32145B;">
        Created with 💜 by Pratiksha Joge
    </strong>
    <br>
    Data Science & Machine Learning Enthusiast
</div>
""", unsafe_allow_html=True)