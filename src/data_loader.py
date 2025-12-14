import pandas as pd
import os
from src.config import Config

SUPPORTED_EXTENSIONS = [".csv", ".tsv", ".json", ".parquet"]


def load_raw_data():

    path = Config.RAW_DATA_PATH
    ext = os.path.splitext(path)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported formats: {SUPPORTED_EXTENSIONS}"
        )

    if ext == ".csv":
        df = pd.read_csv(path).sample(100)
        df.to_csv(path, index=False)
        df.columns = ['overall', 'summary', 'reviewtext']

    elif ext == ".tsv":
        df = pd.read_csv(path, sep="\t")

    elif ext == ".json":
        df = pd.read_json(path, lines=True)  # Amazon review files often use JSON lines

    elif ext == ".parquet":
        df = pd.read_parquet(path)

    else:
        raise ValueError("Unknown file type encountered.")

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    # Amazon dataset typical columns:
    #   reviewText → review text
    #   summary → short summary
    #   overall → rating

    expected_columns = {
        "reviewtext": "feedback",
        "summary": "summary",
        "overall": "rating"
    }

    available_cols = df.columns.tolist()

    # Extract only the relevant columns if they exist
    selected = {}

    for source_col, target_col in expected_columns.items():
        if source_col in df.columns:
            selected[target_col] = df[source_col]
        else:
            print(f"Warning: Column '{source_col}' not found in dataset.")

    # Convert to final DataFrame
    df_out = pd.DataFrame(selected)

    if df_out.empty:
        raise ValueError(
            f"No usable columns found. Expected one of: {list(expected_columns.keys())}. "
            f"Found: {available_cols}"
        )

    print(f"Loaded dataset with {len(df_out)} records and columns: {df_out.columns.tolist()}")
    return df_out



def save_processed_data(df):
    output_path = Config.PROCESSED_DATA_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
