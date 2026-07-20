from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def check_file_exists(file_path: Path) -> None:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )


def save_confusion_matrix(
    y_test,
    predictions,
    labels,
    title: str,
    file_name: str,
) -> None:
    matrix = confusion_matrix(y_test, predictions)

    print("\nConfusion Matrix:")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels,
    )

    display.plot(cmap="Blues")
    plt.title(title)
    plt.tight_layout()

    output_path = MODEL_DIR / file_name
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Confusion matrix saved to: {output_path}")


def print_model_results(
    model_name: str,
    y_test,
    predictions,
    target_names,
) -> float:
    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=target_names,
            zero_division=0,
        )
    )

    return accuracy


def create_general_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    return pipeline


# =========================================================
# DIABETES MODEL
# =========================================================

def train_diabetes_model() -> None:
    file_path = DATASET_DIR / "diabetes.csv"
    check_file_exists(file_path)

    data = pd.read_csv(file_path)

    feature_columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ]

    target_column = "Outcome"

    required_columns = feature_columns + [target_column]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Diabetes dataset missing columns: {missing_columns}"
        )

    X = data[feature_columns].copy()
    y = data[target_column].copy()

    for column in feature_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline.fit(X_train, y_train)

    predictions = numeric_pipeline.predict(X_test)

    accuracy = print_model_results(
        model_name="DIABETES MODEL",
        y_test=y_test,
        predictions=predictions,
        target_names=[
            "No Diabetes",
            "Diabetes",
        ],
    )

    save_confusion_matrix(
        y_test=y_test,
        predictions=predictions,
        labels=[
            "No Diabetes",
            "Diabetes",
        ],
        title="Diabetes Model Confusion Matrix",
        file_name="diabetes_confusion_matrix.png",
    )

    model_data = {
        "model": numeric_pipeline,
        "features": feature_columns,
        "target": target_column,
        "accuracy": accuracy,
    }

    output_path = MODEL_DIR / "diabetes_model.joblib"
    joblib.dump(model_data, output_path)

    print(f"Diabetes model saved to: {output_path}")


# =========================================================
# HEART DISEASE MODEL
# =========================================================

def train_heart_model() -> None:
    file_path = DATASET_DIR / "heart.csv"
    check_file_exists(file_path)

    data = pd.read_csv(file_path)

    data.columns = [
        column.strip()
        for column in data.columns
    ]

    target_column = "target"

    if target_column not in data.columns:
        raise ValueError(
            f"Heart dataset target column '{target_column}' not found."
        )

    X = data.drop(columns=[target_column]).copy()
    y = data[target_column].copy()

    y = pd.to_numeric(
        y,
        errors="coerce",
    )

    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int)

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    for column in numeric_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    pipeline = create_general_pipeline(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = print_model_results(
        model_name="HEART DISEASE MODEL",
        y_test=y_test,
        predictions=predictions,
        target_names=[
            "No Heart Disease",
            "Heart Disease",
        ],
    )

    save_confusion_matrix(
        y_test=y_test,
        predictions=predictions,
        labels=[
            "No Heart Disease",
            "Heart Disease",
        ],
        title="Heart Disease Model Confusion Matrix",
        file_name="heart_confusion_matrix.png",
    )

    model_data = {
        "model": pipeline,
        "features": X.columns.tolist(),
        "target": target_column,
        "accuracy": accuracy,
    }

    output_path = MODEL_DIR / "heart_model.joblib"
    joblib.dump(model_data, output_path)

    print(f"Heart model saved to: {output_path}")


# =========================================================
# KIDNEY DISEASE MODEL
# =========================================================

def clean_kidney_data(
    data: pd.DataFrame,
) -> pd.DataFrame:
    data = data.copy()

    data.columns = [
        column.strip()
        for column in data.columns
    ]

    for column in data.columns:
        if data[column].dtype == "object":
            data[column] = (
                data[column]
                .astype(str)
                .str.strip()
                .replace(
                    {
                        "?": pd.NA,
                        "\t?": pd.NA,
                        "nan": pd.NA,
                        "": pd.NA,
                    }
                )
            )

    return data


def train_kidney_model() -> None:
    file_path = DATASET_DIR / "kidney_disease.csv"
    check_file_exists(file_path)

    data = pd.read_csv(file_path)

    data = clean_kidney_data(data)

    if "id" in data.columns:
        data = data.drop(columns=["id"])

    target_column = "classification"

    if target_column not in data.columns:
        raise ValueError(
            f"Kidney dataset target column "
            f"'{target_column}' not found."
        )

    data[target_column] = (
        data[target_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(
            {
                "ckd": 1,
                "ckd\t": 1,
                "notckd": 0,
                "not ckd": 0,
            }
        )
    )

    data = data.dropna(
        subset=[target_column]
    )

    data = data[
        data[target_column].isin([0, 1])
    ].copy()

    y = data[target_column].astype(int)
    X = data.drop(columns=[target_column]).copy()

    kidney_numeric_columns = [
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

    numeric_columns = [
        column
        for column in kidney_numeric_columns
        if column in X.columns
    ]

    for column in numeric_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    pipeline = create_general_pipeline(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = print_model_results(
        model_name="KIDNEY DISEASE MODEL",
        y_test=y_test,
        predictions=predictions,
        target_names=[
            "No CKD",
            "CKD",
        ],
    )

    save_confusion_matrix(
        y_test=y_test,
        predictions=predictions,
        labels=[
            "No CKD",
            "CKD",
        ],
        title="Kidney Disease Model Confusion Matrix",
        file_name="kidney_confusion_matrix.png",
    )

    model_data = {
        "model": pipeline,
        "features": X.columns.tolist(),
        "target": target_column,
        "accuracy": accuracy,
    }

    output_path = MODEL_DIR / "kidney_model.joblib"
    joblib.dump(model_data, output_path)

    print(f"Kidney model saved to: {output_path}")


# =========================================================
# MAIN
# =========================================================

def main() -> None:
    print("\nStarting model training...\n")

    try:
        train_diabetes_model()
    except Exception as error:
        print(f"\nDiabetes model training failed: {error}")

    try:
        train_heart_model()
    except Exception as error:
        print(f"\nHeart model training failed: {error}")

    try:
        train_kidney_model()
    except Exception as error:
        print(f"\nKidney model training failed: {error}")

    print("\n" + "=" * 50)
    print("MODEL TRAINING PROCESS COMPLETED")
    print("=" * 50)

    print(f"\nModels and graphs saved in:\n{MODEL_DIR}")


if __name__ == "__main__":
    main()