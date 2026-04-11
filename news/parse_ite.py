import json

def parse_itinerary(itinerary_str):
    data = json.loads(itinerary_str)

    parsed = []

    for segment in data:
        for city, days in segment.items():
            for date, details in days.items():
                parsed.append({
                    "city": city,
                    "date": date,
                    "details": details
                })

    return parsed