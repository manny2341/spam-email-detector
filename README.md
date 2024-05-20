# 📧 Spam Email Detector

A natural language processing web app that detects spam emails and SMS messages using four text classification models. Paste any message and get an instant spam or legitimate verdict with a confidence score.

## Demo

Paste any email or SMS → AI analyses word patterns → Instant SPAM or NOT SPAM result with confidence %.

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Multinomial Naive Bayes | ~98% | ~97% | ~93% | ~95% |
| Bernoulli Naive Bayes | ~98% | ~98% | ~91% | ~94% |
| **Logistic Regression ⭐** | **~99%** | **~99%** | **~95%** | **~97%** |
| Linear SVM | ~99% | ~99% | ~95% | ~97% |

> Ranked by **F1 Score** — the right metric when only ~13% of messages are spam (class imbalance).

## Features

- 4 NLP models compared: Naive Bayes (×2), Logistic Regression, Linear SVM
- Precision, Recall, and F1 Score for each model — not just accuracy
- Confidence score on every prediction
- Clickable real spam and ham examples pulled directly from the dataset
- Dataset auto-downloads on first run — no manual setup needed

## Tech Stack

| Layer | Technology |
|-------|-----------|
| NLP | TF-IDF Vectorizer, CountVectorizer (Scikit-Learn) |
| Models | MultinomialNB, BernoulliNB, Logistic Regression, Linear SVC |
| Evaluation | Accuracy, Precision, Recall, F1 Score |
| Web Framework | Flask |
| Dataset | SMS Spam Collection — UCI (5,574 messages) |
| Language | Python |

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/manny2341/spam-email-detector.git
cd spam-email-detector
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Start the app**
```bash
python3 app.py
```
The dataset downloads automatically on first run.

**4. Open in browser**
```
http://127.0.0.1:5012
```

## How It Works

1. Message text is vectorised using **TF-IDF** (unigrams + bigrams)
2. English stop words are removed to reduce noise
3. Model classifies as **spam (1)** or **ham/legitimate (0)**
4. Confidence score returned from `predict_proba`

## Why F1 Score Over Accuracy?

The SMS Spam Collection dataset has only ~13% spam messages. A model that always predicts "not spam" would still score 87% accuracy — but catch zero spam. F1 Score balances precision (don't flag legit messages) and recall (don't miss spam), making it the correct evaluation metric here.

## Project Structure

```
spam-email-detector/
├── app.py               # Flask server, NLP pipeline, model training, prediction API
├── dataset/
│   └── spam.csv         # Auto-downloaded on first run
├── templates/
│   └── index.html       # Message input, model table, live examples, result
├── static/
│   └── style.css        # Dark theme styling
└── requirements.txt
```

## My Other ML Projects

| Project | Description | Repo |
|---------|-------------|------|
| Fake News Detector | NLP — TF-IDF fake vs real news | [fake-news-detector](https://github.com/manny2341/fake-news-detector) |
| Loan Default Predictor | XGBoost — credit risk classification | [loan-default-predictor](https://github.com/manny2341/loan-default-predictor) |
| Heart Attack Predictor | End-to-end classification pipeline | [heart-attack-predictor](https://github.com/manny2341/heart-attack-predictor) |
| Stock Price Predictor | LSTM — 5,884 tickers + crypto | [stock-price-predictor](https://github.com/manny2341/stock-price-predictor) |

## Author

[@manny2341](https://github.com/manny2341)
