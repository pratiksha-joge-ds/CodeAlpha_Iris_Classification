# 🌸 Advanced Iris Flower Classification

An End-to-End Machine Learning Project with an Interactive Streamlit Dashboard.


## 🚀 Live Demo

Try the interactive Iris Flower Classification dashboard:

👉 [Click Here to Open Live Dashboard](https://codealphairisclassification-4ubfqneujxroxzpsdbh8qw.streamlit.app/)


## 📌 Project Overview

This project focuses on classifying Iris flowers into three different species using Machine Learning techniques.

The system predicts the flower species based on four numerical measurements: Sepal Length, Sepal Width, Petal Length, and Petal Width.

It includes Exploratory Data Analysis (EDA), data preprocessing, model training, hyperparameter tuning, model evaluation, and an interactive Streamlit web application.

## 🎯 Project Objectives

- Analyze and understand the Iris flower dataset.
- Perform data cleaning and preprocessing.
- Explore patterns using data visualization.
- Train and compare multiple Machine Learning algorithms.
- Optimize SVM using GridSearchCV.
- Evaluate models using accuracy and cross-validation.
- Identify important features using permutation importance.
- Develop an interactive prediction dashboard using Streamlit.

## 📊 Dataset Description

The project uses the Iris Flower Dataset.

| Dataset Information | Details |
|---|---|
| Total Records | 150 |
| Input Features | 4 |
| Target Classes | 3 |
| Missing Values | 0 |
| Samples per Species | 50 |

### Input Features
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

### Target Classes
- Iris-setosa
- Iris-versicolor
- Iris-virginica

## 🔍 Exploratory Data Analysis

The following analysis was performed:

- Dataset overview and statistical summary.
- Missing value and duplicate detection.
- Species distribution analysis.
- Feature distribution histograms.
- Boxplots and outlier detection.
- Correlation heatmap.
- Pairplot visualization.
- Feature comparison across species.

## 🤖 Machine Learning Algorithms

Five Machine Learning algorithms were trained and evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)

### Model Optimization

- Used StandardScaler for feature scaling.
- Applied Stratified Train-Test Split.
- Performed 5-Fold Stratified Cross-Validation.
- Used GridSearchCV for SVM hyperparameter tuning.
- Applied permutation importance for feature analysis.
- Saved the final model with its preprocessing pipeline using Joblib.

## 🏆 Model Performance

| Model | Test Accuracy |
|---|---:|
| SVM | **96.67%** |
| Logistic Regression | 93.33% |
| KNN | 93.33% |
| Decision Tree | 93.33% |
| Random Forest | 90.00% |

**Selected Model:** Original Support Vector Machine (SVM)

**Test Accuracy:** 96.67%

**5-Fold Cross-Validation Mean Accuracy:** 96.67%

## 📈 Feature Importance

Permutation Importance identified the following important features:

1. Petal Width – Most Important
2. Petal Length – Second Most Important
3. Sepal Width
4. Sepal Length

## 🌐 Streamlit Application Features

The interactive dashboard includes:

- Attractive purple-lavender user interface.
- Four manual flower measurement inputs.
- Real-time Iris species prediction.
- Prediction confidence score.
- Species probability visualization.
- Three Iris flower images.
- Species descriptions and information.
- Dataset insights dashboard.
- Model performance metrics.
- GitHub repository integration.


## 📸 Dashboard Screenshots

### 1. Flower Measurements & Prediction
![Dashboard Top](images/dashboard_top.png)

### 2. Species Probability Analysis
![Probability Analysis](images/dashboard_probability.png)

### 3. Iris Flower Gallery
![Flower Gallery](images/dashboard_gallery.png)

### 4. Dataset Insights & Model Performance
![Model Performance](images/dashboard_performance.png)

### 5. About the Project
![About Section](images/dashboard_about.png)


## 🚀 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook
- Git and GitHub

## 💻 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/pratiksha-joge-ds/CodeAlpha_Iris_Classification.git
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_Iris_Classification
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application will open in your web browser.

## 📁 Project Structure

```text
CodeAlpha_Iris_Classification/
│
├── app/
│   ├── app.py
│   └── app_backup.py
│
├── dataset/
│   └── iris.csv
│
├── images/
│   ├── iris_setosa.jpg.jfif
│   ├── iris_versicolor.jpg.jfif
│   └── iris_virginica.jpg.jfif
│
├── models/
│   └── best_iris_model.pkl
│
├── notebooks/
│   └── iris_classification.ipynb
│
├── visualizations/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 💡 Key Findings

- The Iris dataset contains three balanced flower species.
- Petal measurements provide strong information for species classification.
- SVM achieved the highest test accuracy among the evaluated models.
- Feature scaling improved the machine learning workflow.
- The final model combines preprocessing and classification in one pipeline.

## 👩‍💻 Author

**Pratiksha Joge**

B.Sc. Data Science Student

GitHub: [pratiksha-joge-ds](https://github.com/pratiksha-joge-ds)

## ⭐ Acknowledgement

This project was developed as part of the CodeAlpha Data Science Internship.

---

*If you find this project interesting, feel free to explore the repository and give it a star!*
