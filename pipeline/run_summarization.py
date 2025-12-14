import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_raw_data
from src.generative.summarizer import IssueSummarizer
from tqdm import tqdm


def main():
    df = load_raw_data()

    summarizer = IssueSummarizer()
    df["summary"] = df["feedback"].progress_apply(summarizer.summarize)

    df.to_excel("outputs/model_predictions/summaries.xlsx", index=False)

if __name__ == "__main__":
    tqdm.pandas()
    main()
