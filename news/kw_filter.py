DISASTER_KEYWORDS = [
    "flood", "rain", "landslide", "earthquake",
    "road blocked", "traffic suspended",
    "storm", "snowfall", "avalanche"
]

def filter_disaster_news(articles):
    filtered = []

    for article in articles:
        text = (article["title"] + " " + article["description"]).lower()

        if any(k in text for k in DISASTER_KEYWORDS):
            filtered.append(article)

    return filtered