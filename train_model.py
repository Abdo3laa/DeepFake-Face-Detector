from pathlib import Path

import joblib
import shutil
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
CSV_INPUT = ROOT / "face_embeddings_clib_final.csv"
MODEL_OUTPUT = ROOT / "deepfake_xgb_model_clib_final.pkl"
DEPLOYMENT_MODEL_OUTPUT = ROOT / "deployment" / "model.pkl"
RANDOM_STATE = 42


def main() -> None:
    if not CSV_INPUT.exists():
        raise FileNotFoundError(
            f"Missing {CSV_INPUT}. Run prepare_dataset.py with --dataset first."
        )

    df = pd.read_csv(CSV_INPUT)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    if "label" not in df.columns:
        raise ValueError("Embedding CSV must contain a 'label' column.")

    X = df.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    if set(encoder.classes_) != {"fake", "real"}:
        raise ValueError("Expected exactly two labels: 'fake' and 'real'.")

    class_counts = np.bincount(y_encoded, minlength=len(encoder.classes_))
    if np.any(class_counts == 0):
        raise ValueError("Both real and fake examples are required for training.")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    # Compute the imbalance ratio from training labels only; encoded class 1 is positive.
    train_class_counts = np.bincount(y_train, minlength=len(encoder.classes_))
    scale_pos_weight = float(train_class_counts[0] / train_class_counts[1])

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, target_names=encoder.classes_))
    print(confusion_matrix(y_test, predictions))

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((model, encoder), MODEL_OUTPUT)
    DEPLOYMENT_MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_OUTPUT, DEPLOYMENT_MODEL_OUTPUT)
    print(f"Model saved: {MODEL_OUTPUT}")
    print(f"Deployment bundle saved: {DEPLOYMENT_MODEL_OUTPUT}")


if __name__ == "__main__":
    main()
