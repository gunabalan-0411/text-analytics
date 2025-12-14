from transformers import pipeline

class InsightExtractor:
    def __init__(self, model_name="gpt2"):
        self.generator = pipeline("text-generation", model=model_name)

    def extract_insights(self, customer_text):
        prompt = f"Summarize key customer pain points and actionable insights: {customer_text}"
        result = self.generator(prompt, max_new_tokens=256, num_return_sequences=1)
        return result[0]["generated_text"]
