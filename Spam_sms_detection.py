# Import required libraries
import pandas as pd
import string
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load Dataset
# You can download the dataset from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# Rename the downloaded file to 'spam.csv' or update the path below
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only the useful columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Step 2: Convert labels to binary (spam=1, ham=0)
data['label_num'] = data.label.map({'ham': 0, 'spam': 1})

# Step 3: Clean the text messages
def clean_text(text):
    text = text.lower()                              # lowercase
    text = re.sub(r'\d+', '', text)                  # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()         # remove extra spaces
    return text

data['clean_message'] = data['message'].apply(clean_text)

# Step 4: Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_message'], data['label_num'], test_size=0.2, random_state=42
)

# Step 5: Convert text into numerical features using TF-IDF
tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Step 6: Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Step 7: Predict on test data
y_pred = model.predict(X_test_tfidf)

# Step 8: Evaluate model
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n🔍 Classification Report:\n", classification_report(y_test, y_pred))

# Step 9: Try custom SMS
def predict_sms(message):
    msg_clean = clean_text(message)
    msg_tfidf = tfidf.transform([msg_clean])
    pred = model.predict(msg_tfidf)[0]
    return "🚨 SPAM" if pred == 1 else "✅ NOT SPAM"

# Example tests
print("\nExample Tests:")
print("1:", predict_sms("Congratulations! You've won a $500 gift card. Click here to claim now."))
print("2:", predict_sms("Hey, are we still meeting tomorrow at 6?"))
