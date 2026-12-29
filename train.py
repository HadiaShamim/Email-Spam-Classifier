"""Train and compare models.  Usage: python train.py spam_ham_dataset.csv"""
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from preprocess import clean_text


def load_data(path):
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    df.columns = [c.strip().lower() for c in df.columns]
    # Support the column names used by common spam datasets
    text_col = next((c for c in ("text", "message", "email", "v2") if c in df), None)
    label_col = next((c for c in ("label", "category", "spam", "v1") if c in df), None)
    if not text_col or not label_col:
        sys.exit(f"Need a text column and a label column. Found: {list(df.columns)}")
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(str).str.strip().str.lower().replace({"1": "spam", "0": "ham"})
    return df.drop_duplicates(subset="text")


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python train.py your_dataset.csv")
    df = load_data(sys.argv[1])
    print(f"Emails: {len(df)}\n{df.label.value_counts()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)

    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced"),
    }
    pipelines, scores = {}, {}
    for name, model in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                      max_features=20000, sublinear_tf=True)),
            ("model", model),
        ])
        # Choose the model with cross-validation so the test set stays unseen
        scores[name] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro").mean()
        pipelines[name] = pipe
        print(f"{name}: CV F1 = {scores[name]:.4f}")

    best_name = max(scores, key=scores.get)
    best = pipelines[best_name].fit(X_train, y_train)
    pred = best.predict(X_test)
    labels = list(best.classes_)
    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, pred))

    joblib.dump({
        "pipeline": best,
        "name": best_name,
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred, average="macro"),
        "cv_scores": scores,
        "labels": labels,
        "matrix": confusion_matrix(y_test, pred, labels=labels),
    }, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()