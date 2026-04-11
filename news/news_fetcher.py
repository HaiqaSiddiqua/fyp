import requests
import feedparser
import os
from dotenv import load_dotenv

load_dotenv()

THENEWS_API = "https://api.thenewsapi.com/v1/news/all"
WORLD_NEWS_API = "https://api.worldnewsapi.com/search-news"

THENEWS_API_KEY = os.getenv("THENEWS_API_KEY")
WORLD_NEWS_API_KEY = os.getenv("WORLD_NEWS_API_KEY")


def fetch_news(city):

    articles = []

    # --- TheNewsAPI ---
    try:
        params = {
            "api_token": THENEWS_API_KEY,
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

    except Exception as e:
        print("TheNewsAPI error:", e)

    # --- World News API ---
    try:
        params = {
            "q": city,
            "api_token": WORLD_NEWS_API_KEY
        }

        res = requests.get(WORLD_NEWS_API, params=params)
        data = res.json()

        for item in data.get("articles", []):
            articles.append({
                "title": item["title"],
                "description": item.get("description", "")
            })

    except Exception as e:
        print("WorldNewsAPI error:", e)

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