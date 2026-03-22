"""
=============================================================
  Chronic Kidney Disease Prediction – Flask Backend
  Routes:
    GET  /          → home / input form
    POST /predict   → run prediction, return result
=============================================================
"""

import os
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load saved model payload once at startup
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

with open(MODEL_PATH, "rb") as f:
    payload = pickle.load(f)

model         = payload["model"]
scaler        = payload["scaler"]
feature_names = payload["feature_names"]
le_dict       = payload["le_dict"]
best_name     = payload["best_name"]
all_results   = payload["all_results"]


# ─────────────────────────────────────────────
# Helper – build feature vector from form data
# ─────────────────────────────────────────────
def parse_input(form):
    """
    Convert raw HTML-form values into a numpy array
    that matches the exact column order the model was
    trained on.
    """

    # Categorical feature mappings (same as training)
    cat_map = {
        "rbc"  : {"normal": 1, "abnormal": 0},
        "pc"   : {"normal": 1, "abnormal": 0},
        "pcc"  : {"present": 1, "notpresent": 0},
        "ba"   : {"present": 1, "notpresent": 0},
        "htn"  : {"yes": 1, "no": 0},
        "dm"   : {"yes": 1, "no": 0},
        "cad"  : {"yes": 1, "no": 0},
        "appet": {"good": 1, "poor": 0},
        "pe"   : {"yes": 1, "no": 0},
        "ane"  : {"yes": 1, "no": 0},
    }

    row = []
    for feat in feature_names:
        raw = form.get(feat, "0").strip().lower()
        if feat in cat_map:
            val = cat_map[feat].get(raw, 0)
        else:
            try:
                val = float(raw)
            except ValueError:
                val = 0.0
        row.append(val)

    return np.array(row).reshape(1, -1)


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template(
        "index.html",
        feature_names=feature_names,
        model_name=best_name,
        all_results=all_results,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        X_raw    = parse_input(request.form)
        X_scaled = scaler.transform(X_raw)
        pred     = model.predict(X_scaled)[0]
        proba    = model.predict_proba(X_scaled)[0]

        label    = "CKD Detected" if pred == 1 else "No CKD Detected"
        ckd_prob = round(float(proba[1]) * 100, 2)

        return render_template(
            "index.html",
            feature_names   = feature_names,
            model_name      = best_name,
            all_results     = all_results,
            prediction      = label,
            ckd_prob        = ckd_prob,
            is_ckd          = bool(pred == 1),
            form_data       = request.form,
        )
    except Exception as e:
        return render_template(
            "index.html",
            feature_names = feature_names,
            model_name    = best_name,
            all_results   = all_results,
            error         = str(e),
            form_data     = request.form,
        )


# ─────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
