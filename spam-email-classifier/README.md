# Spam Email Classifier

Classifies text messages/emails as **spam** or **ham** (not spam) using
TF-IDF text vectorization and machine learning classifiers.

## How it works
- Cleans and preprocesses text (lowercasing, removing URLs/punctuation/numbers)
- Converts text to numerical features using **TF-IDF**
- Trains two models: **Naive Bayes** and **Linear SVM**
- Evaluates with Accuracy, Precision, Recall, F1-score, and a confusion matrix
- Demonstrates predictions on sample messages

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run with built-in sample data
```bash
python spam_classifier.py
```

### 3. Run with your own dataset
Provide a CSV with columns: `label, text` (label = `spam` or `ham`)

A popular public dataset is the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

```bash
python spam_classifier.py your_data.csv
```

## Output
- Console: accuracy, precision, recall, F1-score, and classification report for each model
- `confusion_matrices.png`: confusion matrices for both models
- Example predictions on new messages

## Notes
- The built-in dataset is small and for demo purposes; use a larger real dataset for production-quality results.
