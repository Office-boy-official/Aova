from textblob import TextBlob

texts = [
    "I love this product, it's amazing!",
    "This is the worst service I've ever had.",
    "I'm so happy with my purchase, highly recommend!",
    "I'm not satisfied at all with this experience."
]

for text in texts:
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        sentiment = "POSITIVE"
    elif polarity < 0:
        sentiment = "NEGATIVE"
    else:
        sentiment = "NEUTRAL"

    print("Text:", text)
    print("Sentiment:", sentiment)
    print()
