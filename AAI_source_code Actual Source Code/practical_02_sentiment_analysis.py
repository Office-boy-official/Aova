from transformers import pipeline

sentiment_analyzer = pipeline('sentiment-analysis',
                              model='distilbert/distilbert-base-uncased-finetuned-sst-2-english')

texts = [
    "I love this product, it's amazing!",
    "This is the worst service I've ever had.",
    "I'm so happy with my purchase, highly recommend!",
    "I'm not satisfied at all with this experience."
]

def analyze_sentiment(texts):
    for text in texts:
        result = sentiment_analyzer(text)
        label = result[0]['label']
        score = result[0]['score']
        print(f"Text: {text}\nSentiment: {label} (Confidence: {score:.2f})\n")

analyze_sentiment(texts)
