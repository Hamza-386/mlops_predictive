import joblib
import pandas as pd
import yaml
from pathlib import Path

with open("config/params.yaml", "r") as f:
    params = yaml.safe_load(f)

MODEL_FILE = params['paths']['model_file']


def predict_from_dict(d: dict):
    model = joblib.load(MODEL_FILE)
    df = pd.DataFrame([d])
    df.columns = df.columns.str.strip()
    return model.predict(df)[0]


def predict_from_csv(csv_path: str):
    model = joblib.load(MODEL_FILE)
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return model.predict(df)


if __name__ == '__main__':
    # Example with feature names from processed data (exclude 'failure' target)
    example = {
        'temperature': 25.0,
        'pressure': 1.5,
        'temp_over_press': 16.67,
    }
    prediction = predict_from_dict(example)
    print("Prediction:", prediction)
    print("(0 = No failure, 1 = Failure)")