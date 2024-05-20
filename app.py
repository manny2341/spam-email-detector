import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

MODEL_PATH = "model.pkl"
RESULTS_PATH = "results.pkl"


def load_data():
    path = "dataset/spam.csv"
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        df = pd.read_csv(url, sep="\t", header=None, names=["label", "message"])
        df.to_csv(path, index=False)
        print("Dataset downloaded.")
    else:
        df = pd.read_csv(path)
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def train_models():
    df = load_data()
    X = df["message"]
    y = df["label_num"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Multinomial Naive Bayes": (TfidfVectorizer(stop_words="english"), MultinomialNB()),
        "Bernoulli Naive Bayes": (CountVectorizer(binary=True, stop_words="english"), BernoulliNB()),
        "Logistic Regression": (TfidfVectorizer(stop_words="english", ngram_range=(1, 2)), LogisticRegression(max_iter=1000)),
        "Linear SVM": (TfidfVectorizer(stop_words="english", ngram_range=(1, 2)), LinearSVC(max_iter=2000))
    }

    results = []
    best_f1 = 0
    best_pipeline = None
    best_name = ""

    for name, (vec, clf) in models.items():
        pipeline = Pipeline([("vec", vec), ("clf", clf)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = round(accuracy_score(y_test, y_pred) * 100, 2)
        prec = round(precision_score(y_test, y_pred) * 100, 2)
        rec = round(recall_score(y_test, y_pred) * 100, 2)
        f1 = round(f1_score(y_test, y_pred) * 100, 2)
        results.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_pipeline = pipeline
            best_name = name

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_pipeline, f)

    spam_examples = df[df["label"] == "spam"]["message"].head(3).tolist()
    ham_examples = df[df["label"] == "ham"]["message"].head(3).tolist()

    all_results = {
        "model_results": sorted(results, key=lambda x: x["f1"], reverse=True),
        "best_model": best_name,
        "dataset_size": len(df),
        "spam_pct": round(df["label_num"].mean() * 100, 1),
        "spam_examples": spam_examples,
        "ham_examples": ham_examples
    }
    with open(RESULTS_PATH, "wb") as f:
        pickle.dump(all_results, f)

    print("Training complete.")
    for r in results:
        print(f"  {r['model']}: Acc={r['accuracy']}% F1={r['f1']}%")
    return all_results


if os.path.exists(MODEL_PATH) and os.path.exists(RESULTS_PATH):
    print("Loading cached model...")
    with open(RESULTS_PATH, "rb") as f:
        RESULTS = pickle.load(f)
else:
    print("Training models...")
    RESULTS = train_models()

with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)


@app.route("/")
def index():
    return render_template("index.html", results=RESULTS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Please enter a message."}), 400
    pred = int(MODEL.predict([text])[0])
    try:
        prob = MODEL.predict_proba([text])[0]
        confidence = round(float(max(prob)) * 100, 1)
    except Exception:
        confidence = None
    return jsonify({
        "prediction": pred,
        "label": "SPAM" if pred == 1 else "NOT SPAM",
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(debug=False, port=5012)
