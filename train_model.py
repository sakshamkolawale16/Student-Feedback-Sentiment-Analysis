import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from preprocess import clean_text

# Load dataset
data = pd.read_csv("feedback.csv")

X = data["feedback"].apply(clean_text)
y = data["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create improved ML model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=5000
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        C=3.0,
        class_weight="balanced"
    ))
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("MODEL ACCURACY:", accuracy * 100, "%")
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

# Train final model on complete dataset
model.fit(X, y)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sentiment_model.pkl")

print("\nModel saved successfully!")
