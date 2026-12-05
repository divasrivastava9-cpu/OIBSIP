import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Dataset Load (SMS Spam Collection)
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', names=['label', 'message'])

print("Dataset Shape:", df.shape)
print(df['label'].value_counts())

# Label Encode: ham=0, spam=1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Model - Naive Bayes
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Prediction & Evaluation
y_pred = model.predict(X_test_tfidf)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Test Custom Messages
def predict_spam(msg):
    msg_tfidf = vectorizer.transform([msg])
    pred = model.predict(msg_tfidf)[0]
    return "SPAM 🚨" if pred == 1 else "NOT SPAM ✅ (Ham)"

print("\nTest 1:", predict_spam("Congratulations! You have won $1000 cash prize. Click here to claim"))
print("Test 2:", predict_spam("Hey, are we meeting tomorrow for coffee?"))