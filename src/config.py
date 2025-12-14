class Config:
    MODEL_NAME = "distilbert-base-uncased"
    MAX_LEN = 256
    BATCH_SIZE = 16
    NUM_EPOCHS = 3

    # Paths
    RAW_DATA_PATH = "data/raw/customer_feedback/customer_review.csv"
    PROCESSED_DATA_PATH = "data/processed/clean_feedback.csv"
    OUTPUT_REPORT_PATH = "outputs/reports/"
