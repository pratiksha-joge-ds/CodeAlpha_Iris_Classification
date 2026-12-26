# 🌸 Advanced Iris Flower Classification

## 📌 Project Overview
This project uses Machine Learning to classify Iris flowers into three species based on their physical measurements.

The model predicts the flower species using four input features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## 🎯 Project Objectives
- Explore and analyze the Iris dataset.
- Perform data cleaning and preprocessing.
- Visualize feature distributions and relationships.
- Train and compare multiple Machine Learning algorithms.
- Optimize the SVM model using GridSearchCV.
- Build an interactive prediction application using Streamlit.

## 📊 Dataset
- Total Records: 150
- Total Features: 4
- Target Classes: 3
- Missing Values: 0

## 🤖 Machine Learning Algorithms
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)

## 🏆 Model Performance

| Model | Test Accuracy |
|---|---:|
| SVM | 96.67% |
| Logistic Regression | 93.33% |
| KNN | 93.33% |
| Decision Tree | 93.33% |
| Random Forest | 90.00% |

**Selected Model:** Support Vector Machine (SVM)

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

## 💻 How to Run the Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder
```bash
cd CodeAlpha_Iris_Classification
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application
```bash
python -m streamlit run app/app.py
```

## 📁 Project Structure
```text
CodeAlpha_Iris_Classification/
├── dataset/
├── notebooks/
├── models/
├── visualizations/
├── src/
├── app/
│   └── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🌐 Application Features
- Interactive flower measurement inputs.
- Real-time species prediction.
- Prediction confidence score.
- Species information.
- Prediction probability chart.

## 📈 Key Findings
- Petal Width is the most important feature according to permutation importance.
- Petal Length is the second most important feature.
- SVM achieved the highest test accuracy among the evaluated models.

## 👩‍💻 Author
**Pratiksha Joge**

B.Sc. Data Science Student 