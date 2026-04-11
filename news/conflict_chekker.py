from regional_map import map_to_city

def check_conflict(events, itinerary_item):
    alerts = []

    city = itinerary_item["city"]
    date = itinerary_item["date"]

    for event in events:
        mapped_city = map_to_city(event["location"])

        if mapped_city == city and event["date"] == date:
            alerts.append({
                "city": city,
                "date": date,
                "event": event["event_type"],
                "impact": event["impact"]
            })

    return alerts