"""Load saved model and evaluate on test set (prints classification report).
Usage:
    python src/evaluate_model.py
"""
import pandas as pd
import joblib
from sklearn.metrics import classification_report, accuracy_score
import yaml
from pathlib import Path

with open("config/params.yaml", "r") as f:
    params = yaml.safe_load(f)

MODEL_FILE = params['paths']['model_file']
PROC_DIR = Path(params['paths']['processed'])

if __name__ == '__main__':
    test_df = pd.read_csv(PROC_DIR / 'processed_test.csv')
    test_df.columns = test_df.columns.str.strip()
    target_col = 'failure'
    if target_col not in test_df.columns:
        print("Test set has no target column; skipping evaluation")
    else:
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]
        model = joblib.load(MODEL_FILE)
        preds = model.predict(X_test)
        print("Accuracy:", accuracy_score(y_test, preds))
        print(classification_report(y_test, preds))