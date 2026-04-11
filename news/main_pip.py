import json

from dotenv import load_dotenv
from disaster_agent import run_disaster_agent
from langchain_openai import ChatOpenAI

load_dotenv()
# -----------------------------
# 1. Initialize LLM
# -----------------------------
llm = ChatOpenAI(
    model="deepseek/deepseek-v3.2",
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)

# -----------------------------
# 2. Your Itinerary (INPUT)
# -----------------------------
itinerary_json = """
[
  {
    "Gilgit": {
      "2026-02-20": {
        "attractions": ["Shandur Pass"],
        "food": [
          "Karomber Lake Trek Base Camp",
          "Shandur Polo Ground Stalls",
          "Shandur Polo Festival Food Tents"
        ],
        "souvenir_shops": [],
        "lodging": ["DairKhaar Balim", "Shandur Hotel & Restaurant"]
      }
    }
  },
  {
    "Skardu": {
      "2026-02-21": {
        "attractions": [
          "Sarfaranga Cold Desert",
          "City Park Skardu",
          "Shayoka Waterfall",
          "Shiger Fort (Shigar Fort)"
        ],
        "food": [
          "Shangrila Resort Restaurant",
          "Lala's Kitchen",
          "Skardu Balti Restaurant"
        ],
        "souvenir_shops": [],
        "lodging": [
          "Family Friend Guest House Skardu",
          "Gangchan Camping Sides"
        ]
      }
    }
  }
]
"""

# -----------------------------
# 3. Run Disaster Agent
# -----------------------------
alerts = run_disaster_agent(itinerary_json, llm)


# -----------------------------
# 4. Output Results
# -----------------------------
if not alerts:
    print("✅ No risks detected. Itinerary is safe.")
else:
    print("⚠️ Travel Alerts Detected:\n")

    for alert in alerts:
        print(f"City: {alert['city']}")
        print(f"Date: {alert['date']}")
        print(f"Event: {alert['event']}")
        print(f"Impact: {alert['impact']}")
        print("-" * 40)