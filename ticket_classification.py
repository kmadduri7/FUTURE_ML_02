import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# Load Dataset
df = pd.read_csv("all_tickets_processed_improved_v3.csv")

# Text Cleaning
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

df["clean_text"] = df["Document"].apply(clean_text)

# Create Priority Column
def priority(category):

    if category in ["Access", "Administrative rights"]:
        return "High"

    elif category in ["Hardware", "Storage"]:
        return "Medium"

    else:
        return "Low"

df["Priority"] = df["Topic_group"].apply(priority)

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean_text"])

# -------------------------------
# CATEGORY CLASSIFICATION
# -------------------------------

y = df["Topic_group"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nCATEGORY CLASSIFICATION")
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# -------------------------------
# PRIORITY PREDICTION
# -------------------------------

y_priority = df["Priority"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_priority, test_size=0.2, random_state=42
)

priority_model = LogisticRegression(max_iter=1000)

priority_model.fit(X_train, y_train)

priority_pred = priority_model.predict(X_test)

print("\nPRIORITY PREDICTION")
print("Accuracy:", accuracy_score(y_test, priority_pred))
print(classification_report(y_test, priority_pred))

# -------------------------------
# SAMPLE PREDICTION
# -------------------------------

ticket = "Unable to login after password reset"

ticket = clean_text(ticket)

ticket_vector = tfidf.transform([ticket])

category = model.predict(ticket_vector)[0]
priority = priority_model.predict(ticket_vector)[0]

print("\nCUSTOM TICKET")
print("Predicted Category:", category)
print("Predicted Priority:", priority)