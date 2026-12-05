# 📧 Email Spam Detection

SMS / Email messages ko dekh ke predict karna ki wo Spam hai ya Ham (Not Spam).

## 📌 Problem Statement
Roz hazaro spam messages aate hai - lottery, prize, fake links wale.
Is project me Machine Learning se automatically detect karenge ki message Spam hai ya nahi.

## 🛠️ Tech Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes

## 📂 Dataset
- SMS Spam Collection Dataset
- Total 5572 messages
- 2 Labels:
    - Ham (Not Spam) - 4825
    - Spam - 747

## ⚙️ Steps
1. Dataset Load kiya
2. Labels ko Encode kiya (Ham = 0, Spam = 1)
3. Text ko TF-IDF se numbers me convert kiya
4. Train-Test Split kiya (80% Train, 20% Test)
5. Multinomial Naive Bayes model train kiya
6. Accuracy aur Confusion Matrix se evaluate kiya

## 📊 Result
- **Accuracy: ~97%**
- Spam messages ko achhe se detect karta hai
- Custom messages pe bhi test kiya:
    - "You have won $1000" -> SPAM 🚨
    - "Meeting tomorrow?" -> NOT SPAM ✅

## ▶️ How to Run
```bash
pip install pandas scikit-learn
python Email_Spam_Detection.py