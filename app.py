# =============================================================
# CREDIT SCORING MODEL — Backend (Flask API)
# =============================================================
# Install dependencies:
#   pip install flask flask-cors numpy pandas scikit-learn joblib
#
# Run:
#   python app.py
#
# API runs at: http://localhost:5000
# =============================================================

import os
import joblib
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from flask import Flask, request, jsonify
from flask_cors import CORS

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    f1_score, precision_score, recall_score, accuracy_score
)
from sklearn.pipeline import Pipeline

app = Flask(__name__)
CORS(app)

# ── Global state (loaded once at startup) ──
TRAINED_MODELS  = {}
EVAL_RESULTS    = {}
DATASET_INFO    = {}

FEATURE_COLS = [
    'age', 'income', 'loan_amount', 'debt_to_income',
    'payment_history', 'credit_utilization', 'num_credit_lines',
    'num_late_payments', 'employment_years',
    'loan_to_income', 'late_payment_rate', 'income_per_emp_year',
    'risk_score', 'loan_purpose_enc', 'age_group_enc',
]


# ─────────────────────────────────────────────
# DATA & FEATURE HELPERS
# ─────────────────────────────────────────────

def generate_credit_dataset(n_samples=5000, random_state=42):
    np.random.seed(random_state)
    n = n_samples

    age                = np.random.randint(20, 70, n)
    income             = np.random.lognormal(10.8, 0.5, n).clip(20000, 300000).astype(int)
    loan_amount        = (income * np.random.uniform(0.1, 0.8, n)).astype(int)
    debt_to_income     = np.random.beta(2, 5, n).round(3)
    payment_history    = np.random.randint(0, 100, n)
    credit_utilization = np.random.beta(2, 4, n).round(3)
    num_credit_lines   = np.random.randint(1, 15, n)
    num_late_payments  = np.random.poisson(1.5, n).clip(0, 20)
    employment_years   = np.random.randint(0, 30, n)
    loan_purpose       = np.random.choice(
        ['home', 'car', 'education', 'personal', 'business'], n
    )

    credit_score = (
          0.35 * payment_history
        + 0.20 * (1 - credit_utilization) * 100
        + 0.15 * np.log1p(income) / np.log1p(300000) * 100
        + 0.10 * (1 - debt_to_income) * 100
        + 0.10 * np.minimum(employment_years / 30, 1) * 100
        - 0.10 * num_late_payments * 5
    ) + np.random.normal(0, 8, n)

    creditworthy = (credit_score >= 50).astype(int)

    return pd.DataFrame({
        'age': age, 'income': income, 'loan_amount': loan_amount,
        'debt_to_income': debt_to_income, 'payment_history': payment_history,
        'credit_utilization': credit_utilization, 'num_credit_lines': num_credit_lines,
        'num_late_payments': num_late_payments, 'employment_years': employment_years,
        'loan_purpose': loan_purpose, 'creditworthy': creditworthy,
    })


def engineer_features(df):
    df = df.copy()
    df['loan_to_income']      = (df['loan_amount'] / df['income']).round(4)
    df['late_payment_rate']   = (df['num_late_payments'] / (df['num_credit_lines'] + 1)).round(4)
    df['income_per_emp_year'] = (df['income'] / (df['employment_years'] + 1)).round(2)
    df['risk_score']          = (
          df['debt_to_income']     * 0.3
        + df['credit_utilization'] * 0.3
        + df['late_payment_rate']  * 0.2
        + df['loan_to_income']     * 0.2
    ).round(4)

    df['age_group'] = pd.cut(
        df['age'], bins=[18, 30, 40, 50, 60, 100],
        labels=['18-30', '31-40', '41-50', '51-60', '60+']
    )
    le = LabelEncoder()
    df['loan_purpose_enc'] = le.fit_transform(df['loan_purpose'])
    df['age_group_enc']    = le.fit_transform(df['age_group'].astype(str))
    return df


def build_models():
    return {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')),
        ]),
        'Decision Tree': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                           random_state=42, class_weight='balanced')),
        ]),
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=200, max_depth=12,
                                           min_samples_leaf=10, random_state=42,
                                           class_weight='balanced', n_jobs=-1)),
        ]),
    }


def train_all_models():
    """Train all models and cache results in memory."""
    global TRAINED_MODELS, EVAL_RESULTS, DATASET_INFO

    df = generate_credit_dataset()
    df = engineer_features(df)

    counts = df['creditworthy'].value_counts().to_dict()
    DATASET_INFO = {
        'total_samples': len(df),
        'good_credit': int(counts.get(1, 0)),
        'bad_credit':  int(counts.get(0, 0)),
        'features':    FEATURE_COLS,
    }

    X = df[FEATURE_COLS]
    y = df['creditworthy']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = build_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_aucs = cross_val_score(model, X_train, y_train, cv=cv,
                                  scoring='roc_auc', n_jobs=-1)

        cm = confusion_matrix(y_test, y_pred).tolist()
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        report = classification_report(y_test, y_pred,
                                       target_names=['Bad Credit', 'Good Credit'],
                                       output_dict=True)

        TRAINED_MODELS[name] = model
        EVAL_RESULTS[name] = {
            'accuracy':   round(accuracy_score(y_test, y_pred), 4),
            'precision':  round(precision_score(y_test, y_pred), 4),
            'recall':     round(recall_score(y_test, y_pred), 4),
            'f1':         round(f1_score(y_test, y_pred), 4),
            'roc_auc':    round(roc_auc_score(y_test, y_prob), 4),
            'cv_auc_mean': round(float(cv_aucs.mean()), 4),
            'cv_auc_std':  round(float(cv_aucs.std()), 4),
            'confusion_matrix': cm,
            'roc_curve': {
                'fpr': [round(float(v), 4) for v in fpr[::10]],
                'tpr': [round(float(v), 4) for v in tpr[::10]],
            },
            'classification_report': report,
        }

    # Feature importances from Random Forest
    rf_clf = TRAINED_MODELS['Random Forest'].named_steps['clf']
    importances = rf_clf.feature_importances_
    EVAL_RESULTS['feature_importance'] = {
        feat: round(float(imp), 5)
        for feat, imp in zip(FEATURE_COLS, importances)
    }

    print("  All models trained successfully.")


# ─────────────────────────────────────────────
# API ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return jsonify({'status': 'Credit Scoring API is running', 'version': '1.0'})


@app.route('/api/train', methods=['POST'])
def train():
    """Train all models (or re-train)."""
    try:
        train_all_models()
        return jsonify({
            'success': True,
            'message': 'All 3 models trained successfully.',
            'models': list(TRAINED_MODELS.keys()),
            'dataset': DATASET_INFO,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/results', methods=['GET'])
def get_results():
    """Return evaluation metrics for all models."""
    if not EVAL_RESULTS:
        return jsonify({'success': False, 'error': 'Models not trained yet. POST /api/train first.'}), 400
    return jsonify({'success': True, 'results': EVAL_RESULTS, 'dataset': DATASET_INFO})


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict creditworthiness for one applicant.

    Expected JSON body:
    {
        "age": 35, "income": 60000, "loan_amount": 20000,
        "debt_to_income": 0.3, "payment_history": 80,
        "credit_utilization": 0.4, "num_credit_lines": 5,
        "num_late_payments": 1, "employment_years": 8,
        "loan_purpose": "car",
        "model": "Random Forest"   <-- optional, defaults to Random Forest
    }
    """
    if not TRAINED_MODELS:
        return jsonify({'success': False, 'error': 'Models not trained yet. POST /api/train first.'}), 400

    try:
        data = request.get_json()
        model_name = data.pop('model', 'Random Forest')

        if model_name not in TRAINED_MODELS:
            return jsonify({'success': False, 'error': f'Unknown model: {model_name}'}), 400

        required = ['age', 'income', 'loan_amount', 'debt_to_income', 'payment_history',
                    'credit_utilization', 'num_credit_lines', 'num_late_payments',
                    'employment_years', 'loan_purpose']
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({'success': False, 'error': f'Missing fields: {missing}'}), 400

        df = pd.DataFrame([data])
        df = engineer_features(df)
        X  = df[FEATURE_COLS]

        model    = TRAINED_MODELS[model_name]
        prob     = float(model.predict_proba(X)[0][1])
        decision = int(model.predict(X)[0])

        # Risk tier
        if prob >= 0.75:
            risk_tier = 'Low Risk'
        elif prob >= 0.50:
            risk_tier = 'Medium Risk'
        elif prob >= 0.30:
            risk_tier = 'High Risk'
        else:
            risk_tier = 'Very High Risk'

        return jsonify({
            'success':    True,
            'model_used': model_name,
            'decision':   'APPROVED' if decision == 1 else 'REJECTED',
            'probability': round(prob, 4),
            'risk_tier':  risk_tier,
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/models', methods=['GET'])
def list_models():
    """List available models and their top-level metrics."""
    if not EVAL_RESULTS:
        return jsonify({'success': False, 'error': 'Models not trained yet.'}), 400

    summary = {
        name: {
            'accuracy': res['accuracy'],
            'roc_auc':  res['roc_auc'],
            'f1':       res['f1'],
        }
        for name, res in EVAL_RESULTS.items()
        if name != 'feature_importance'
    }
    return jsonify({'success': True, 'models': summary})


# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("\n=== Credit Scoring API ===")
    print("Training models on startup...")
    train_all_models()
    print("Starting Flask server at http://localhost:5000\n")
    app.run(debug=True, port=5000)
