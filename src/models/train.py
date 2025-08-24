import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/spam_model.joblib")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

def train_and_evaluate():
    # Load data
    try:
        train_df = pd.read_csv(TRAIN_PATH)
        test_df = pd.read_csv(TEST_PATH)
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return

    # Drop rows with missing messages or labels
    train_df = train_df.dropna(subset=["message", "label"])
    test_df = test_df.dropna(subset=["message", "label"])

    X_train, y_train = train_df["message"], train_df["label"]
    X_test, y_test = test_df["message"], test_df["label"]

    print("📊 Training label distribution:")
    print(y_train.value_counts())

    models = {
        "NaiveBayes": MultinomialNB(),
        "ComplementNB": ComplementNB(),
        "LogReg": LogisticRegression(max_iter=500, class_weight="balanced"),
        "SVM": LinearSVC(class_weight="balanced")
    }

    results = {}
    best_model = None
    best_f1 = 0
    best_name = None

    for name, clf in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
            ("clf", clf)
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        report = classification_report(y_test, y_pred, target_names=["ham", "spam"], output_dict=True)
        results[name] = report

        f1 = report["weighted avg"]["f1-score"]
        if f1 > best_f1:
            best_f1 = f1
            best_model = pipe
            best_name = name

        print(f"\n🔎 Evaluation for {name}:")
        print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

        # Save confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["ham", "spam"],
                    yticklabels=["ham", "spam"])
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.savefig(REPORTS_DIR / f"cm_{name}.png")
        plt.close()

    # Save best model
    joblib.dump(best_model, MODEL_PATH)

    # Save metrics
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Training complete! Best model = {best_name} (F1 = {best_f1:.3f})")
    print(f"💾 Saved at {MODEL_PATH}")

if __name__ == "__main__":
    train_and_evaluate()
