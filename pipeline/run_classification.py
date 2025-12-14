import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from src.data_loader import load_raw_data
from src.preprocess import preprocess_dataframe
from src.models.classifier import TextClassifier

def main():
    df = load_raw_data()
    df = preprocess_dataframe(df)

    classifier = TextClassifier(num_labels=5)
    df["predicted_class"] = classifier.predict(df["clean_text"].tolist())

    df.to_excel("outputs/model_predictions/classification_output.xlsx", index=False)

if __name__ == "__main__":
    main()
