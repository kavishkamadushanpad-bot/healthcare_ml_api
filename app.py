from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)
CORS(app)


def load_model(file_name: str) -> dict[str, Any]:
    model_path = MODEL_DIR / file_name

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model_package = joblib.load(model_path)

    if not isinstance(model_package, dict):
        raise ValueError(
            f"Invalid model package: {file_name}"
        )

    return model_package


diabetes_package = load_model("diabetes_model.joblib")
heart_package = load_model("heart_model.joblib")
kidney_package = load_model("kidney_model.joblib")


def read_json() -> dict[str, Any]:
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        raise ValueError("Valid JSON data is required.")

    return data


def create_input_frame(
    data: dict[str, Any],
    feature_columns: list[str],
) -> pd.DataFrame:
    missing_fields = [
        field
        for field in feature_columns
        if field not in data
    ]

    if missing_fields:
        raise ValueError(
            f"Missing input fields: {missing_fields}"
        )

    row = {
        field: data[field]
        for field in feature_columns
    }

    return pd.DataFrame([row])


def get_prediction_result(
    model_package: dict[str, Any],
    input_frame: pd.DataFrame,
    disease_name: str,
) -> dict[str, Any]:
    model = model_package["model"]

    prediction = int(model.predict(input_frame)[0])

    confidence = 0.0

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_frame)[0]
        confidence = float(max(probabilities) * 100)

    model_accuracy = float(
        model_package.get("accuracy", 0.0) * 100
    )

    if prediction == 1:
        if confidence >= 75:
            risk_level = "High"
        else:
            risk_level = "Medium"

        result_name = disease_name
    else:
        risk_level = "Low"
        result_name = f"No {disease_name} Detected"

    return {
        "prediction": prediction,
        "diseaseName": result_name,
        "riskLevel": risk_level,
        "confidence": round(confidence, 2),
        "modelAccuracy": round(model_accuracy, 2),
    }


@app.get("/")
def home():
    return jsonify(
        {
            "message": "Healthcare ML API is running",
            "availableModels": [
                "Diabetes",
                "Heart Disease",
                "Kidney Disease",
            ],
        }
    )


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "success",
            "message": "API and models loaded successfully",
        }
    )


@app.post("/predict/diabetes")
def predict_diabetes():
    try:
        data = read_json()

        features = diabetes_package["features"]

        input_frame = create_input_frame(
            data,
            features,
        )

        for column in features:
            input_frame[column] = pd.to_numeric(
                input_frame[column],
                errors="raise",
            )

        result = get_prediction_result(
            diabetes_package,
            input_frame,
            "Diabetes",
        )

        return jsonify(
            {
                "status": "success",
                **result,
            }
        )

    except Exception as error:
        return jsonify(
            {
                "status": "error",
                "message": str(error),
            }
        ), 400


@app.post("/predict/heart")
def predict_heart():
    try:
        data = read_json()

        features = heart_package["features"]

        input_frame = create_input_frame(
            data,
            features,
        )

        result = get_prediction_result(
            heart_package,
            input_frame,
            "Heart Disease",
        )

        return jsonify(
            {
                "status": "success",
                **result,
            }
        )

    except Exception as error:
        return jsonify(
            {
                "status": "error",
                "message": str(error),
            }
        ), 400


@app.post("/predict/kidney")
def predict_kidney():
    try:
        data = read_json()

        features = kidney_package["features"]

        input_frame = create_input_frame(
            data,
            features,
        )

        numeric_columns = [
            "age",
            "bp",
            "sg",
            "al",
            "su",
            "bgr",
            "bu",
            "sc",
            "sod",
            "pot",
            "hemo",
            "pcv",
            "wc",
            "rc",
        ]

        for column in numeric_columns:
            if column in input_frame.columns:
                input_frame[column] = pd.to_numeric(
                    input_frame[column],
                    errors="coerce",
                )

        result = get_prediction_result(
            kidney_package,
            input_frame,
            "Kidney Disease",
        )

        return jsonify(
            {
                "status": "success",
                **result,
            }
        )

    except Exception as error:
        return jsonify(
            {
                "status": "error",
                "message": str(error),
            }
        ), 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
    )