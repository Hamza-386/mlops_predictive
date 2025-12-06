import sys
from pathlib import Path
import pandas as pd
import pytest

# ensure project root is on sys.path so `src` package imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import src.data_preprocessing as dp

def test_load_csv_reads_file(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    # create a small CSV
    df = pd.DataFrame({"a":[1,2], "b":["x","y"]})
    (raw_dir / "sensor.csv").write_text(df.to_csv(index=False))
    # patch module RAW_DIR to the temp raw_dir
    dp.RAW_DIR = raw_dir
    out = dp.load_csv("sensor.csv")
    assert list(out.columns) == ["a", "b"]
    assert out.shape == (2,2)

def test_basic_clean_strips_and_fills():
    df = pd.DataFrame([
        {" A ":1, " B ":2, "num":10},
        {" A ":1, " B ":2, "num":10},
        {" A ":None, " B ":None, "num":None},
        {" A ":3, " B ":4, "num":None},
    ])
    cleaned = dp.basic_clean(df)
    assert "A" in cleaned.columns
    assert cleaned.shape[0] == 2
    assert (cleaned["num"] == 10).any()

def test_engineer_features_adds_ratio():
    df = pd.DataFrame({"temperature":[100.0,50.0],"pressure":[25.0,5.0]})
    out = dp.engineer_features(df.copy())
    assert "temp_over_press" in out.columns
    expected = df["temperature"] / (df["pressure"] + 1e-6)
    pd.testing.assert_series_equal(out["temp_over_press"], expected, check_names=False)