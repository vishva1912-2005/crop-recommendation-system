"""
AI-Based Crop Recommendation System Using Machine Learning
------------------------------------------------------------
Flask Web Application

Farmer soil + weather values input kudutha:
- Top 3 suitable crops confidence %-oda recommend pannum
- NPK level vachu simple fertilizer suggestion-um kudukum

Run:  python app.py
Open: http://127.0.0.1:5000
"""

import os

import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Train panna model + scaler load pandrom
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# Ovvoru input-kum valid range (field name, label, min, max, unit)
FIELDS = [
    ("N", "Nitrogen (N)", 0, 200, "kg/ha"),
    ("P", "Phosphorus (P)", 0, 200, "kg/ha"),
    ("K", "Potassium (K)", 0, 250, "kg/ha"),
    ("temperature", "Temperature", 0, 50, "°C"),
    ("humidity", "Humidity", 0, 100, "%"),
    ("ph", "Soil pH", 0, 14, ""),
    ("rainfall", "Rainfall", 0, 400, "mm"),
]


def fertilizer_suggestion(n, p, k):
    """
    Rule-based fertilizer suggestion.
    NPK values low / medium / high-aa nu paathu guidance kudukum.
    Idhu oru simple advisory dhaan, soil test report dhaan final.
    """
    suggestions = []

    if n < 40:
        suggestions.append(
            "Nitrogen (N) LOW — Urea / organic manure (FYM, compost) add pannunga."
        )
    elif n > 100:
        suggestions.append(
            "Nitrogen (N) HIGH — Urea adhigam podadheenga, crop damage aagalam."
        )
    else:
        suggestions.append("Nitrogen (N) MEDIUM — Correct level-la iruku.")

    if p < 30:
        suggestions.append(
            "Phosphorus (P) LOW — DAP / Single Super Phosphate (SSP) add pannunga."
        )
    elif p > 90:
        suggestions.append(
            "Phosphorus (P) HIGH — Phosphorus fertilizer thevai illa."
        )
    else:
        suggestions.append("Phosphorus (P) MEDIUM — Correct level-la iruku.")

    if k < 30:
        suggestions.append(
            "Potassium (K) LOW — MOP (Muriate of Potash) add pannunga."
        )
    elif k > 100:
        suggestions.append(
            "Potassium (K) HIGH — Potash fertilizer thevai illa."
        )
    else:
        suggestions.append("Potassium (K) MEDIUM — Correct level-la iruku.")

    return suggestions


@app.route("/")
def home():
    return render_template("index.html", fields=FIELDS, result=None, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    values = {}
    errors = []

    # Input validation: number-aa, range-kulla irukka nu check pandrom
    for field, label, minimum, maximum, unit in FIELDS:
        raw = request.form.get(field, "").strip()
        try:
            value = float(raw)
        except ValueError:
            errors.append(f"{label}: correct number podunga.")
            continue
        if value < minimum or value > maximum:
            errors.append(
                f"{label}: {minimum} to {maximum} {unit} range-kulla podunga."
            )
            continue
        values[field] = value

    if errors:
        return render_template(
            "index.html",
            fields=FIELDS,
            result=None,
            error=" ".join(errors),
            form_values=request.form,
        )

    # Model input order: N, P, K, temperature, humidity, ph, rainfall
    input_data = np.array(
        [
            [
                values["N"],
                values["P"],
                values["K"],
                values["temperature"],
                values["humidity"],
                values["ph"],
                values["rainfall"],
            ]
        ]
    )
    input_scaled = scaler.transform(input_data)

    # predict_proba: ovvoru crop-kum probability (confidence) varum
    probabilities = model.predict_proba(input_scaled)[0]
    top3_index = np.argsort(probabilities)[::-1][:3]

    top3 = [
        {
            "crop": model.classes_[i].title(),
            "confidence": round(float(probabilities[i]) * 100, 2),
        }
        for i in top3_index
    ]

    result = {
        "top3": top3,
        "best_crop": top3[0]["crop"],
        "fertilizer": fertilizer_suggestion(values["N"], values["P"], values["K"]),
        "inputs": values,
    }

    return render_template(
        "index.html",
        fields=FIELDS,
        result=result,
        error=None,
        form_values=request.form,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
