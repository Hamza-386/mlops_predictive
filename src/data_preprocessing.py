import pandas as pd
from pathlib import Path
import yaml
import pandas as pd

# locate project root relative to this file (src/ -> parent is project root)
BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config" / "params.yaml"

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Config file not found: {CONFIG_PATH}\nCreate config/params.yaml or run from project root."
    )

with open(CONFIG_PATH, "r") as f:
    params = yaml.safe_load(f)

RAW_DIR = BASE_DIR / params["paths"]["raw"]
PROC_DIR = BASE_DIR / params["paths"]["processed"]
PROC_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(filename: str) -> pd.DataFrame:
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {path}\n"
            "Check config/params.yaml (paths.raw) or create the file/folder."
        )
    return pd.read_csv(path)


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # strip column names
    df.columns = df.columns.str.strip()
    # drop duplicates
    df = df.drop_duplicates()
    # drop rows with all NaNs
    df = df.dropna(how="all")
    # fill simple missing values (median for numeric)
    num_cols = df.select_dtypes(include=["number"]).columns
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # example: rolling stats if timestamped sensors exist
    # if 'timestamp' in df.columns:
    #     df['timestamp'] = pd.to_datetime(df['timestamp'])
    #     df = df.sort_values('timestamp')
    #     df['vib_roll_mean_3'] = df['vibration'].rolling(3, min_periods=1).mean()
    # generic: add simple ratios
    if 'temperature' in df.columns and 'pressure' in df.columns:
        df['temp_over_press'] = df['temperature'] / (df['pressure'] + 1e-6)
    return df


if __name__ == '__main__':
    # adjust filenames as needed
    raw_train = 'sensor_train.csv'
    raw_test = 'sensor_test.csv'

    print("Loading raw data...")
    train = load_csv(raw_train)
    test = load_csv(raw_test)

    print("Cleaning data...")
    train = basic_clean(train)
    test = basic_clean(test)

    print("Feature engineering...")
    train = engineer_features(train)
    test = engineer_features(test)

    # make sure target column is present in train
    # expected target column: 'failure' (0/1) — change if different
    PROCESSED_TRAIN = PROC_DIR / 'processed_train.csv'
    PROCESSED_TEST = PROC_DIR / 'processed_test.csv'

    train.to_csv(PROCESSED_TRAIN, index=False)
    test.to_csv(PROCESSED_TEST, index=False)

    print(f"Saved processed train to {PROCESSED_TRAIN}")
    print(f"Saved processed test to {PROCESSED_TEST}")