import re
import pandas as pd

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_dataframe(df: pd.DataFrame, text_col="feedback"):
    df["clean_text"] = df[text_col].apply(clean_text)
    return df
