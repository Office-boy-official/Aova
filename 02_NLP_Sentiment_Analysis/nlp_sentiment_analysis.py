"""
Aim: Building a natural language processing (NLP) model for sentiment analysis or text classification.
"""

from transformers import pipeline


def analyze_sentiment(texts: list[str], analyzer) -> None:
    for text in texts:
        result = analyzer(text)[0]
        label = result["label"]
        score = result["score"]
        print(f"Text: {text}\nSentiment: {label} (Confidence: {score:.2f})\n")


def main() -> None:
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )

    texts = [
        "I love this product, it's amazing!",
        "This is the worst service I've ever had.",
        "I'm so happy with my purchase, highly recommend!",
        "I'm not satisfied at all with this experience.",
    ]

    analyze_sentiment(texts, sentiment_analyzer)


if __name__ == "__main__":
    main()
