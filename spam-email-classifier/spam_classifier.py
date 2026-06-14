"""
Spam Email Classifier
----------------------
Classifies emails/SMS messages as "spam" or "ham" (not spam) using
text preprocessing (TF-IDF) and Naive Bayes / SVM classifiers.

Works with:
  1. A real CSV dataset with columns: label, text   (label = spam/ham)
  2. A small built-in sample dataset (default) for quick demos.

Usage:
    python spam_classifier.py                 # uses built-in sample data
    python spam_classifier.py data.csv         # uses your own CSV
"""

import sys
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)


# --------------------------------------------------------------------------
# 1. SAMPLE DATA (used if no CSV provided)
# --------------------------------------------------------------------------
SAMPLE_DATA = [
    ("spam", "WINNER!! You have been selected to receive a $900 cash prize! Call now to claim."),
    ("spam", "Congratulations! You won a free iPhone. Click this link to claim your reward now!"),
    ("spam", "URGENT: Your account has been suspended. Verify your details immediately to avoid closure."),
    ("spam", "Get cheap loans with no credit check! Apply now and get cash today."),
    ("spam", "You have won a lottery of $1,000,000! Send your bank details to claim."),
    ("spam", "FREE entry into our weekly competition. Text WIN to 80086 now!"),
    ("spam", "Limited offer! Buy one get one free on all products. Click here to shop now."),
    ("spam", "Your Netflix subscription has expired. Update your payment info at this link."),
    ("spam", "Hot singles in your area are waiting to chat with you. Sign up free now!"),
    ("spam", "Claim your free vacation package now! Limited time offer, act fast!"),
    ("spam", "You've been pre-approved for a $5000 credit card. Click to apply instantly."),
    ("spam", "Make money fast working from home! No experience needed, start today."),
    ("spam", "Your package could not be delivered. Click here to reschedule and pay a small fee."),
    ("spam", "Act now! This exclusive deal expires in 1 hour. Don't miss out!"),
    ("spam", "Reminder: Your prize of $500 gift card is waiting. Claim before it expires."),
    ("ham", "Hey, are we still meeting for lunch tomorrow at noon?"),
    ("ham", "Can you send me the report before end of day? Thanks."),
    ("ham", "I had a great time at dinner last night, let's do it again soon."),
    ("ham", "Don't forget to pick up milk and eggs on your way home."),
    ("ham", "The meeting has been rescheduled to 3 PM on Thursday."),
    ("ham", "Happy birthday! Hope you have an amazing day."),
    ("ham", "Could you review my code before I push it to the repository?"),
    ("ham", "Let's catch up this weekend, it's been a while."),
    ("ham", "I'll be running about 10 minutes late for our call."),
    ("ham", "Thanks for helping me move last weekend, I really appreciate it."),
    ("ham", "The kids' school project is due next Monday, let's start it tonight."),
    ("ham", "Can you confirm the flight times for our trip next month?"),
    ("ham", "I left the documents on your desk, let me know if you need anything else."),
    ("ham", "Are you free for a quick call this afternoon to discuss the project?"),
    ("ham", "Just checking in to see how you're doing. Call me when you can."),
    ("ham", "The wifi password for the office is on the whiteboard."),
    ("spam", "Final notice: pay your overdue invoice now to avoid legal action."),
    ("spam", "Click here to unlock your bonus reward points before they expire today!"),
    ("spam", "Your computer has a virus! Download this tool immediately to fix it."),
    ("spam", "Earn $5000 a week from home with this simple online opportunity."),
    ("spam", "You have an unclaimed parcel waiting. Pay the customs fee to release it."),
    ("ham", "Mom called, she wants to know if we're coming for dinner on Sunday."),
    ("ham", "Great job on the presentation today, the client loved it."),
    ("ham", "Please find attached the invoice for last month's services."),
    ("ham", "Can you grab coffee with me before the standup meeting?"),
    ("ham", "I'll send over the updated schedule once I finish reviewing it."),
]


def load_data(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        # Try to standardize common column name variants
        cols = {c.lower(): c for c in df.columns}
        label_col = cols.get("label") or cols.get("category") or cols.get("class")
        text_col = cols.get("text") or cols.get("message") or cols.get("email")
        df = df.rename(columns={label_col: "label", text_col: "text"})
        df = df[["label", "text"]].dropna()
        print(f"Loaded {len(df)} rows from {csv_path}")
    else:
        df = pd.DataFrame(SAMPLE_DATA, columns=["label", "text"])
        print(f"Using built-in sample dataset ({len(df)} messages)")

    df["label"] = df["label"].str.lower().map(
        lambda x: 1 if x in ("spam", "1") else 0
    )
    return df


# --------------------------------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)        # URLs
    text = re.sub(r"[^a-z\s]", " ", text)              # punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --------------------------------------------------------------------------
# 3. TRAIN & EVALUATE
# --------------------------------------------------------------------------
def train_models(df):
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.25, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "SVM (Linear)": LinearSVC(),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        cm = confusion_matrix(y_test, preds)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
        }

        print(f"\n{name}")
        print(f"  Accuracy : {acc:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall   : {rec:.3f}")
        print(f"  F1-score : {f1:.3f}")
        print("  Classification report:")
        print(classification_report(y_test, preds, target_names=["ham", "spam"], zero_division=0))

    return results, vectorizer, X_test, y_test


# --------------------------------------------------------------------------
# 4. PREDICT NEW MESSAGES
# --------------------------------------------------------------------------
def predict_message(model, vectorizer, message):
    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    return "SPAM" if pred == 1 else "HAM"


# --------------------------------------------------------------------------
# 5. VISUALIZATION
# --------------------------------------------------------------------------
def plot_confusion_matrices(results, output_path="confusion_matrices.png"):
    fig, axes = plt.subplots(1, len(results), figsize=(11, 4.5))
    if len(results) == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(
            res["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
            xticklabels=["ham", "spam"], yticklabels=["ham", "spam"], ax=ax
        )
        ax.set_title(f"{name}\nAccuracy: {res['accuracy']:.2f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    print(f"\nSaved chart to {output_path}")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None

    df = load_data(csv_path)
    results, vectorizer, X_test, y_test = train_models(df)

    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} (F1 = {results[best_name]['f1']:.3f})")

    # Demo predictions
    samples = [
        "Congratulations! You've won a free cruise. Call now to claim your prize!",
        "Hey, can you send me the meeting notes from today?",
    ]
    print("\nSample predictions:")
    for msg in samples:
        result = predict_message(best_model, vectorizer, msg)
        print(f"  [{result}] {msg}")

    plot_confusion_matrices(results)


if __name__ == "__main__":
    main()
