"""Train a model from processed files and save model to disk. Also logs to MLflow.
Usage:
    python src/train_model.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
from pathlib import Path
import yaml
import mlflow
import mlflow.sklearn

# load params
with open("config/params.yaml", "r") as f:
    params = yaml.safe_load(f)

PROC_DIR = Path(params['paths']['processed'])
MODEL_DIR = Path(params['paths']['model_dir'])
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = params['paths']['model_file']

RANDOM_STATE = params['random_state']
TEST_SIZE = params['test_size']

MODEL_CFG = params['model']

MLFLOW_EXPERIMENT = params['mlflow']['experiment_name']
mlflow.set_experiment(MLFLOW_EXPERIMENT)


def load_processed():
    train = pd.read_csv(PROC_DIR / 'processed_train.csv')
    test = pd.read_csv(PROC_DIR / 'processed_test.csv')
    return train, test


if __name__ == '__main__':
    train_df, test_df = load_processed()

    # clean column names
    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    # set target
    target_col = 'failure'  # change if your dataset uses different name
    if target_col not in train_df.columns:
        raise KeyError(f"Target column '{target_col}' not found in training data. Columns: {train_df.columns.tolist()}")

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]

    X_test = test_df.drop(columns=[target_col]) if target_col in test_df.columns else test_df.dropna(axis=1, how='all')
    y_test = test_df[target_col] if target_col in test_df.columns else None

    # Train model (skip MLflow logging due to dependency inference hang)
    model = RandomForestClassifier(**MODEL_CFG)
    model.fit(X_train, y_train)

    # save model
    joblib.dump(model, MODEL_FILE)
    # mlflow.sklearn.log_model(model, artifact_path="model")  # Commented out due to importlib_metadata hang

    # evaluate
    preds = model.predict(X_train)
    train_acc = accuracy_score(y_train, preds)
    # mlflow.log_metric('train_accuracy', train_acc)

    print("Model trained and saved to", MODEL_FILE)
    if y_test is not None:
        preds_test = model.predict(X_test)
        test_acc = accuracy_score(y_test, preds_test)
        f1 = f1_score(y_test, preds_test, zero_division=0)
        print("Test accuracy:", test_acc)
        print("F1 score:", f1)
        print(classification_report(y_test, preds_test))
        # mlflow.log_metric('test_accuracy', test_acc)
        # mlflow.log_metric('test_f1', f1)