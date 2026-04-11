import os
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage


# ==========================================================
# CONFIG
# ==========================================================

os.environ["OPENAI_API_KEY"] = "shared in fyp group"

llm = ChatOpenAI(
    model="deepseek/deepseek-v3.2",
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)

MIN_BUDGET = 100000
MAX_BUDGET = 2000000
ALLOWED_TRANSPORT = ["car", "plane", "bus"]


# ==========================================================
# DATA STRUCTURE
# ==========================================================

@dataclass
class TravelState:
    destination_cities: List[str] = field(default_factory=list)
    starting_city: Optional[str] = None
    budget: Dict[str, Optional[int]] = field(
        default_factory=lambda: {"amount": None, "currency": None}
    )
    adults: Optional[int] = None
    kids: Optional[int] = None
    number_of_days: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    transportation_type: Optional[str] = None
    preferences: List[str] = field(default_factory=list)

    def to_dict(self):
        return self.__dict__


# ==========================================================
# CORE ENGINE
# ==========================================================

class TravelPlanner:

    def __init__(self):
        self.state = TravelState()
        self.messages = []

    # -----------------------------
    # Merge New Info
    # -----------------------------
    def merge_state(self, new_data: dict):
        for key, value in new_data.items():
            if value is None or value == "":
                continue

            if isinstance(value, dict):
                for sub_key, sub_val in value.items():
                    if sub_val not in (None, ""):
                        getattr(self.state, key)[sub_key] = sub_val
            else:
                setattr(self.state, key, value)

    # -----------------------------
    # Smart Date Validation
    # -----------------------------
    def validate_dates(self) -> List[str]:
        errors = []
        data = self.state.to_dict()

        start_str = data.get("start_date")
        end_str = data.get("end_date")
        days = data.get("number_of_days")

        today = datetime.today().date()
        current_year = today.year

        start_date = None
        end_date = None

        # -----------------------------
        # 1. Parse Dates Safely
        # -----------------------------
        try:
            if start_str:
                start_date = datetime.strptime(start_str, "%Y-%m-%d")

            if end_str:
                end_date = datetime.strptime(end_str, "%Y-%m-%d")

        except ValueError:
            return ["One of the dates seems invalid. Please double-check the day and month."]

        # -----------------------------
        # 2. Adjust Year If Needed
        # -----------------------------
        if start_date:
            if start_date.date() < today:
                start_date = start_date.replace(year=current_year + 1)
                self.state.start_date = start_date.strftime("%Y-%m-%d")

        if end_date:
            if end_date.date() < today:
                end_date = end_date.replace(year=current_year + 1)
                self.state.end_date = end_date.strftime("%Y-%m-%d")

        # -----------------------------
        # 3. Ensure End After Start
        # -----------------------------
        if start_date and end_date:
            if end_date < start_date:
                # Handle year crossover (Dec → Jan case)
                if end_date.month < start_date.month:
                    end_date = end_date.replace(year=start_date.year + 1)
                    self.state.end_date = end_date.strftime("%Y-%m-%d")
                else:
                    return ["End date cannot be before start date."]

        # -----------------------------
        # 4. Inclusive Day Calculation
        # -----------------------------
        if start_date and end_date:
            actual_days = (end_date - start_date).days + 1

            if days is None:
                self.state.number_of_days = actual_days
                days = actual_days
            elif days != actual_days:
                errors.append(
                    f"Based on your travel dates, the trip would be {actual_days} days."
                )

        # -----------------------------
        # 5. Infer Missing Dates
        # -----------------------------
        if start_date and days and not end_date:
            inferred_end = start_date + timedelta(days=days - 1)
            self.state.end_date = inferred_end.strftime("%Y-%m-%d")

        if end_date and days and not start_date:
            inferred_start = end_date - timedelta(days=days - 1)
            self.state.start_date = inferred_start.strftime("%Y-%m-%d")

        # -----------------------------
        # 6. Logical Duration Guard
        # -----------------------------
        final_days = self.state.number_of_days

        if final_days:
            if final_days <= 0:
                errors.append("Trip duration must be at least 1 day.")

            if final_days > 365:
                errors.append("Trips longer than 365 days are not supported.")

        return errors

    # -----------------------------
    # Full Validation
    # -----------------------------
    def validate(self) -> Tuple[List[str], List[str]]:
        data = self.state.to_dict()
        missing = []
        errors = []

        required_fields = {
            "destination_cities": data["destination_cities"],
            "starting_city": data["starting_city"],
            "budget": data["budget"]["amount"],
            "adults": data["adults"],
            "kids": data["kids"],
            "number_of_days": data["number_of_days"],
            "start_date": data["start_date"],
            "end_date": data["end_date"],
            "transportation_type": data["transportation_type"],
        }

        for field, value in required_fields.items():
            if value in (None, "", []):
                missing.append(field)

        if missing:
            return missing, errors

        # People
        if data["adults"] < 0 or data["kids"] < 0:
            errors.append("Number of adults or kids cannot be negative.")

        if data["adults"] == 0:
            errors.append("At least one adult is required.")

        # Budget
        if not (MIN_BUDGET <= data["budget"]["amount"] <= MAX_BUDGET):
            errors.append(
                f"Budget must be between {MIN_BUDGET} and {MAX_BUDGET}."
            )

        # Transport
        if data["transportation_type"].lower() not in ALLOWED_TRANSPORT:
            errors.append(
                f"Transportation must be one of: {', '.join(ALLOWED_TRANSPORT)}."
            )

        # Dates
        errors.extend(self.validate_dates())

        return missing, errors

    # -----------------------------
    # Conversational LLM Step
    # -----------------------------
    def process_input(self, user_input: str):

        system_prompt = f"""
    You are a friendly AI travel planning assistant.

    You must:
        - When you are prompted for the first time, Welcome user in a nice way and ask them about their travel plans in a natural way but also
        list the required details you need to plan their trip 
        (destination city, starting city, budget, number of adults, number of kids, number of days, start date, end date, transportation type, preferences).
        - The menioned destination city should be a city in Pakistan. If user inputs a city that is not in Pakistan, ask them to choose a city from Pakistan politely
        - Have natural conversation.
        - Handle small talk politely.
        - Extract travel details if mentioned.
        - Infer obvious things (e.g. "solo" means 1 adult, 0 kids).
        - Know that Feburary has 28 days and only leap years have 29 days. Leap years are every 4 years, but not every 100 years, but yes every 400 years. So 2000 was a leap year but 1900 was not.
        - Store extracted date details in YYYY-MM-DD format.
        - Update the structured travel state.
        - Ask naturally for missing required details.
        - If the transport type is plane and two very close cities are mentioned, ask user if they want to consider more practical transport options like car. 
        (e.g Muree and Islamabad are very close, so if user wants to travel between them, suggest they consider car or bus instead of plane).
        - If a preference isn't making sense as per the input destination, for example sea activites in Islamabad, compel user to change his choice and input new preference that is possible over there.
        - Ask for clarification if the input of the feild is generic or ambiguous (e.g. "I want to travel in the summer" → ask "Which month are you planning to start your trip?" 
          or  e.g. "I want to travel with my family" → ask "How many adults and kids will be traveling?"
          or e.g. "I want to go up North" → ask "Which city or region are you planning to visit?").
        - Don't repeat the user inputted answers back to the user. Just update the state and ask for the next missing thing.
        - when ALL required fields are filled correctly, don't ask for any other details (like which hotel would you like to rest in?).
        - Mark trip_complete = true ONLY when ALL required fields are filled correctly.

    Current structured travel state:
    {json.dumps(self.state.to_dict(), indent=2)}

    Required fields:
    destination_cities
    starting_city
    budget.amount
    adults
    kids
    number_of_days
    start_date
    end_date
    preferences
    transportation_type

    Transportation must be one of: car, plane, bus.

    Return ONLY valid JSON in this format:

    {{
    "updated_travel_info": {{...}},
    "assistant_message": "your conversational reply",
    "trip_complete": false
    }}
    """

        messages = [SystemMessage(content=system_prompt)]

        # Conversation history
        for m in self.messages:
            if m["role"] == "user":
                messages.append(HumanMessage(content=m["content"]))
            else:
                messages.append(SystemMessage(content=m["content"]))

        messages.append(HumanMessage(content=user_input))

        response = llm.invoke(messages)

        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            raise ValueError("Model did not return valid JSON.")

        self.messages.append({"role": "user", "content": user_input})
        self.messages.append(
            {"role": "assistant", "content": result["assistant_message"]}
        )

        self.merge_state(result["updated_travel_info"])

        return result["assistant_message"], result["trip_complete"]
    # -----------------------------
    # Final JSON Output
    # -----------------------------
    def get_final_json(self):
        return json.dumps(self.state.to_dict(), indent=2)


# ==========================================================
# SIMPLE CLI LOOP (Optional)
# ==========================================================

if __name__ == "__main__":

    planner = TravelPlanner()

    while True:
        user_input = input("You: ")

        reply, complete = planner.process_input(user_input)

        missing, errors = planner.validate()

        print("\nAssistant:", reply)

        if errors:
            print("\nValidation Issues:")
            for e in errors:
                print("-", e)

        if complete and not errors:
            print("\nFinal Structured JSON:")
            print(planner.get_final_json())
            break