# 🌸 Iris Flower Classification

Iris flower ki measurements dekh ke uski species predict karne wala Machine Learning project.

## 📌 Problem Statement
Flower ke 4 features diye hai - Sepal Length, Sepal Width, Petal Length, Petal Width.
Inse predict karna hai ki flower kaunsi species ka hai:
- Setosa
- Versicolor
- Virginica

## 🛠️ Tech Used
- Python
- Pandas
- Scikit-learn
- Matplotlib & Seaborn

## 📂 Dataset
- Scikit-learn ka `load_iris()` dataset use kiya
- Total 150 samples, 4 features

## ⚙️ Steps
1. Data Load kiya
2. Train-Test Split kiya (80% Train, 20% Test)
3. Logistic Regression model train kiya
4. Accuracy aur Confusion Matrix se evaluate kiya

## 📊 Result
- **Accuracy: 100%**
- Confusion Matrix me 0 error
- Setosa: 10/10 sahi
- Versicolor: 9/9 sahi
- Virginica: 11/11 sahi

## ▶️ How to Run
```bash
pip install pandas scikit-learn seaborn matplotlib
python iris_flower_classification.py