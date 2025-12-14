from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

class IntentExtractor:
    def __init__(self, model_name="distilbert-base-uncased", num_labels=4):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )

    def extract(self, texts):
        inputs = self.tokenizer(texts, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return torch.argmax(outputs.logits, dim=1).numpy()
