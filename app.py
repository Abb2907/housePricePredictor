"""
Step 5: Flask API backend.
Input: house details (JSON)
Output: predicted price
"""

from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load model and features
model = joblib.load("models/model.pkl")
feature_cols = joblib.load("models/features.pkl")


@app.route("/")
def home():
    return render_template("index.html", features=feature_cols)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Handle both JSON and form data
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        # Build feature array in correct order
        features = []
        for col in feature_cols:
            val = data.get(col)
            if val is None:
                return jsonify({"error": f"Missing feature: {col}"}), 400
            features.append(float(val))

        prediction = model.predict([features])[0]

        if request.is_json:
            return jsonify({
                "predicted_price": round(prediction, 2),
                "currency": "USD"
            })
        else:
            return render_template(
                "index.html",
                features=feature_cols,
                prediction=f"${prediction:,.0f}",
                form_data=data
            )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
