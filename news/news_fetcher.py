import requests
import feedparser

THENEWS_API = "https://api.thenewsapi.com/v1/news/all"
WORLD_NEWS_API = "https://api.worldnewsapi.com/search-news"

def fetch_news(city):
    articles = []

    # --- TheNewsAPI ---
    try:
        params = {
            "api_token": "sr4BbxhOea6DbhwvP9JRyJ8ETcLLmuWJOJd5llgy",
            "search": city,
            "language": "en"
        }
        res = requests.get(THENEWS_API, params=params)
        data = res.json()

        for item in data.get("data", []):
            articles.append({
                "title": item["title"],
                "description": item.get("description", "")
            })
    except:
        pass

    # --- World News API ---
    try:
        params = {
            "q": city,
            "api_token": "sr4BbxhOea6DbhwvP9JRyJ8ETcLLmuWJOJd5llgy"
        }
        res = requests.get(WORLD_NEWS_API, params=params)
        data = res.json()

        for item in data.get("articles", []):
            articles.append({
                "title": item["title"],
                "description": item.get("description", "")
            })
    except:
        pass

    # --- RSS feeds ---
    rss_urls = [
        "https://tribune.com.pk/feed/home",
        "https://www.thenews.com.pk/rss/1/1",
        "https://www.express.pk/rss/"
    ]

    for url in rss_urls:
        feed = feedparser.parse(url)
        for entry in feed.entries:
            articles.append({
                "title": entry.title,
                "description": entry.get("summary", "")
            })

    return articles