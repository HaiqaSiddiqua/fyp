from parse_ite import parse_itinerary
from news_fetcher import fetch_news
from llm_extraction import extract_event_with_llm
from conflict_chekker import check_conflict
from kw_filter import filter_disaster_news
import json


def load_demo_events():

    with open("demo_disaster.json", "r") as f:
        return json.load(f)
    
def load_demo_news():

    with open("demo_news.txt", "r", encoding="utf-8") as f:

        articles = f.read().split("\n\n")

    formatted_articles = []

    for article in articles:

        if article.strip():

            formatted_articles.append({
                "title": article,
                "description": ""
            })

    return formatted_articles
    
def run_disaster_agent(itinerary_str, llm):

    # 1. Parse itinerary if it is in string format
    itinerary = parse_itinerary(itinerary_str)
    all_alerts = []

    for item in itinerary:

        city = item["city"]

        # 1. Fetch news
        articles = fetch_news(city)
        
        demo_articles = load_demo_news()

        articles.extend(demo_articles)

        # 2. Filter disaster news
        disaster_articles = filter_disaster_news(articles)

        events = []
        # events = load_demo_events()

        # 3. Extract structured events
        for article in disaster_articles:
            event = extract_event_with_llm(article, llm)
            
            if event:
                event["source"] = "api"
                events.append(event)

        # 4. Check conflicts
        alerts = check_conflict(events, item)

        all_alerts.extend(alerts)
    print("All Alerts:")
    for alert in all_alerts:
        print(f"{alert['date']} - {alert['city']}: {alert['event']} (Impact: {alert['impact']})")

    return all_alerts