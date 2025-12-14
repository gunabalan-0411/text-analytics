import sys
import os
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_raw_data
from src.generative.insight_extractor import InsightExtractor

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def main():
    df = load_raw_data()

    extractor = InsightExtractor()
    df["insights"] = df["feedback"].progress_apply(extractor.extract_insights)

    df.to_excel("outputs/reports/customer_insights.xlsx", index=False)

if __name__ == "__main__":
    tqdm.pandas()
    main()
