# Predictive Maintenance MLOps Project

## Quick start

1. Create virtual env and activate

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Put your raw CSVs in `data/raw/` with names `sensor_train.csv` and `sensor_test.csv`.

3. Run preprocessing:

```bash
python src/data_preprocessing.py
```

4. Train model:

```bash
python src/train_model.py
```

5. Serve API locally:

```bash
uvicorn src.app:app --reload
```

6. Visit `http://127.0.0.1:8000/docs` to test the prediction endpoint.
# mlops_predictive
