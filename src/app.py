from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import yaml
import pandas as pd

with open("config/params.yaml", "r") as f:
    params = yaml.safe_load(f)

MODEL_FILE = params['paths']['model_file']
model = joblib.load(MODEL_FILE)
app = FastAPI(title="Predictive Maintenance API")

# define expected schema
class SensorInput(BaseModel):
    temperature: float
    pressure: float
    temp_over_press: float

@app.get("/")
def read_root():
    return {"message": "Predictive Maintenance API is up"}

@app.post("/predict")
def predict(payload: SensorInput):
    d = payload.dict()
    df = pd.DataFrame([d])
    df = df.fillna(0)
    preds = model.predict(df)
    return {"prediction": int(preds[0])}