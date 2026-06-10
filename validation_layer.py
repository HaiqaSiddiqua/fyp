# feature added to handle duplicates in plan.

import os
from dotenv import load_dotenv
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# ==========================================================
# CONFIG
# ==========================================================

load_dotenv()
api_key = os.environ.get("API_KEY")

llm = ChatOpenAI(
    model="openai/gpt-5.2",
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)

MIN_BUDGET = 100000
MAX_BUDGET = 2000000
ALLOWED_TRANSPORT = ["car", "plane", "bus"]

# ==========================================================
# DATA CLASSES
# ==========================================================

@dataclass
class CitySegment:
    city: str
    segment_index: int = 0          # 0-based position — the canonical identity key
    number_of_days: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    transport_from_previous: Optional[str] = None
    preferences: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "segment_index": self.segment_index,
            "city": self.city,
            "number_of_days": self.number_of_days,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "transport_from_previous": self.transport_from_previous,
            "preferences": self.preferences,
        }


@dataclass
class TravelState:
    starting_city: Optional[str] = None
    adults: Optional[int] = None
    kids: Optional[int] = None
    food: bool = False
    souvenir_shopping: bool = False
    budget: Dict[str, Optional[int]] = field(
        default_factory=lambda: {"amount": None, "currency": None}
    )
    total_start_date: Optional[str] = None
    total_end_date: Optional[str] = None
    segments: List[CitySegment] = field(default_factory=list)

    def to_dict(self):
        return {
            "starting_city": self.starting_city,
            "adults": self.adults,
            "kids": self.kids,
            "food": self.food,
            "souvenir_shopping": self.souvenir_shopping,
            "budget": self.budget,
            "total_start_date": self.total_start_date,
            "total_end_date": self.total_end_date,
            "segments": [seg.to_dict() for seg in self.segments],
        }


# ==========================================================
# CORE ENGINE
# ==========================================================

class TravelPlanner:

    def __init__(self):
        self.state = TravelState()
        self.conversation_history: List[Dict[str, str]] = []

    # ------------------------------------------------------------------
    # Merge New Info into State (index-based — handles duplicate cities)
    # ------------------------------------------------------------------
    def merge_state(self, new_data: dict):
        global_fields = [
            "starting_city", "adults", "kids",
            "food", "souvenir_shopping",
            "total_start_date", "total_end_date",
        ]
        for f in global_fields:
            if f in new_data and new_data[f] not in (None, ""):
                setattr(self.state, f, new_data[f])

        # Budget
        if "budget" in new_data:
            for k, v in new_data["budget"].items():
                if v not in (None, ""):
                    self.state.budget[k] = v

        # ------------------------------------------------------------------
        # Segments — reconcile by segment_index, NOT by city name.
        # This is what allows Karachi → Lahore → Islamabad → Lahore to
        # produce three distinct segments (indices 0, 1, 2) even though
        # Lahore appears twice.
        # ------------------------------------------------------------------
        if "segments" in new_data:
            new_segments_data = new_data["segments"]

            # If the LLM forgot to include segment_index, assign by position
            for pos, sd in enumerate(new_segments_data):
                if sd.get("segment_index") is None:
                    sd["segment_index"] = pos

            # Which indices does the new list contain?
            incoming_indices = {int(sd["segment_index"]) for sd in new_segments_data}

            # Drop segments that the LLM intentionally removed
            self.state.segments = [
                seg for seg in self.state.segments
                if seg.segment_index in incoming_indices
            ]

            # Fast lookup of existing segments by their index
            existing_by_index: Dict[int, CitySegment] = {
                seg.segment_index: seg for seg in self.state.segments
            }

            rebuilt: List[CitySegment] = []
            for sd in new_segments_data:
                idx = int(sd["segment_index"])
                city_name = (sd.get("city") or "").strip()
                if not city_name:
                    continue

                seg = existing_by_index.get(idx)
                if seg is None:
                    seg = CitySegment(city=city_name, segment_index=idx)
                else:
                    # Allow in-place city rename (e.g. "Balochistan" → "Quetta")
                    seg.city = city_name

                for f in [
                    "number_of_days", "start_date", "end_date",
                    "transport_from_previous", "preferences",
                ]:
                    val = sd.get(f)
                    if val not in (None, ""):
                        setattr(seg, f, val)

                rebuilt.append(seg)

            # Store in index order
            self.state.segments = sorted(rebuilt, key=lambda s: s.segment_index)

    # ------------------------------------------------------------------
    # Auto-Compute Segment Dates
    # ------------------------------------------------------------------
    def auto_compute_segment_dates(self):
        errors = []
        s = self.state

        if not s.total_start_date:
            return errors
        if not s.segments or not all(seg.number_of_days for seg in s.segments):
            return errors

        try:
            current_date = datetime.strptime(s.total_start_date, "%Y-%m-%d")
        except ValueError:
            errors.append("Trip start date format is invalid.")
            return errors

        for seg in s.segments:
            seg.start_date = current_date.strftime("%Y-%m-%d")
            seg.end_date = (
                current_date + timedelta(days=seg.number_of_days - 1)
            ).strftime("%Y-%m-%d")
            current_date += timedelta(days=seg.number_of_days)

        return errors

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate_global_fields(self):
        errors = []
        s = self.state

        if not s.starting_city:
            errors.append("Starting city is required.")
        if s.adults is None:
            errors.append("Number of adults is required.")
        elif s.adults <= 0:
            errors.append("At least one adult is required.")
        if s.kids is None:
            errors.append("Number of kids is required.")
        elif s.kids < 0:
            errors.append("Number of kids cannot be negative.")
        if not s.budget["amount"]:
            errors.append("Budget amount is required.")
        elif not (MIN_BUDGET <= s.budget["amount"] <= MAX_BUDGET):
            errors.append(
                f"Budget must be between {MIN_BUDGET:,} and {MAX_BUDGET:,}."
            )
        if not s.total_start_date:
            errors.append("Trip start date is required.")
        if not s.total_end_date:
            errors.append("Trip end date is required.")

        return errors

    def validate_segments_structure(self):
        errors = []

        if not self.state.segments:
            errors.append("At least one destination city is required.")
            return errors

        for idx, seg in enumerate(self.state.segments):
            label = f"Stop {idx + 1} ({seg.city})" if seg.city else f"Stop {idx + 1}"

            if not seg.city:
                errors.append(f"Stop {idx + 1}: City name is missing.")
            if seg.number_of_days is not None and seg.number_of_days <= 0:
                errors.append(f"{label}: Number of days must be positive.")
            if seg.number_of_days is not None and seg.number_of_days > 365:
                errors.append(f"{label}: Stay cannot exceed 365 days.")
            if seg.transport_from_previous:
                if seg.transport_from_previous.lower() not in ALLOWED_TRANSPORT:
                    errors.append(
                        f"{label}: Transport must be one of "
                        f"{', '.join(ALLOWED_TRANSPORT)}."
                    )
            if not seg.preferences:
                errors.append(
                    f"{label}: Preferences are required — "
                    f"please say what you'd like to do there."
                )

        return errors

    def validate_total_day_consistency(self):
        errors = []
        s = self.state

        if not s.total_start_date or not s.total_end_date:
            return errors
        if not s.segments:
            return errors

        try:
            trip_start = datetime.strptime(s.total_start_date, "%Y-%m-%d")
            trip_end = datetime.strptime(s.total_end_date, "%Y-%m-%d")
        except ValueError:
            errors.append("Trip date format is invalid.")
            return errors

        if trip_end < trip_start:
            errors.append("Trip end date cannot be before start date.")
            return errors

        total_trip_days = (trip_end - trip_start).days + 1
        allocated_days = sum(
            seg.number_of_days for seg in s.segments if seg.number_of_days
        )

        if allocated_days:
            if allocated_days > total_trip_days:
                errors.append(
                    f"Total allocated days ({allocated_days}) exceed "
                    f"trip duration ({total_trip_days} days)."
                )
            elif total_trip_days - allocated_days > 1:
                errors.append(
                    f"There are {total_trip_days - allocated_days} unplanned "
                    f"days. Please allocate them to a city."
                )

        return errors

    def validate(self):
        errors = []
        errors.extend(self.validate_global_fields())
        errors.extend(self.validate_segments_structure())
        errors.extend(self.auto_compute_segment_dates())
        errors.extend(self.validate_total_day_consistency())
        return errors

    def is_ready_to_finalize(self):
        if self.validate():
            return False
        for seg in self.state.segments:
            if not seg.preferences:
                return False
        return True

    # ------------------------------------------------------------------
    # Build LLM message list with rolling history (context without bloat)
    # ------------------------------------------------------------------
    def _build_llm_messages(self, system_prompt: str, user_input: str):
        messages = [SystemMessage(content=system_prompt)]
        MAX_HISTORY_TURNS = 8
        for turn in self.conversation_history[-MAX_HISTORY_TURNS:]:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        messages.append(HumanMessage(content=user_input))
        return messages

    # ------------------------------------------------------------------
    # Main Process
    # ------------------------------------------------------------------
    def process_input(self, user_input: str):

        current_state_json = json.dumps(self.state.to_dict(), indent=2)

        current_validation_errors = self.validate()
        validation_context = (
            "\n".join(f"- {e}" for e in current_validation_errors)
            if current_validation_errors
            else "None"
        )

        system_prompt = f"""
You are a friendly AI travel planning assistant for inter-city trips within Pakistan.

=== CURRENT TRAVEL STATE ===
{current_state_json}

=== CURRENT VALIDATION ISSUES (Python-detected) ===
{validation_context}

=== YOUR RESPONSIBILITIES ===

1. FIRST MESSAGE:
   - Welcome the user and ask about their travel plans.
   - You handle inter-city travel only — not activities within a city.
   - Required fields: starting city, destination city/cities (in order), total trip
     start date, total trip end date, budget, adults, kids, days per city,
     transport between cities, and preferences per city.

2. DUPLICATE CITY NAMES — CRITICAL RULE:
   - A user can visit the same city more than once (e.g. Lahore → Islamabad → Lahore).
   - Each visit is a SEPARATE segment with its own unique segment_index.
   - NEVER merge two visits to the same city into one segment.
   - Example route: Karachi → Lahore → Islamabad → Lahore
       segment_index 0: Lahore    (first visit)
       segment_index 1: Islamabad
       segment_index 2: Lahore    (second visit — different index, same city name)
   - The segment_index is the only unique identity. City name alone is NOT unique.

3. SEGMENT HANDLING:
   - Preserve the order in which cities are mentioned.
   - When the user asks to REMOVE a city, drop it from the segments list and
     tell the user how many days are now unallocated.
   - When the user gives a vague region (e.g. "Balochistan"), ask for the specific
     city. Replace the vague entry at its existing segment_index — do NOT add a new one.
   - Return the FULL segments list every single time (including unchanged segments).
   - Indices must stay stable: if segment 0 is Lahore, it stays segment_index 0 even
     after other segments are added or removed.
   - After a removal, compact the indices so they are contiguous starting from 0.

4. GLOBAL FIELDS:
   - starting_city, adults, kids, budget, total_start_date, total_end_date.
   - "solo" → 1 adult, 0 kids.
   - "family" → ask how many adults and kids.
   - Food/dining/restaurant mentions → food: true.
   - Shopping/souvenir mentions → souvenir_shopping: true.

5. PREFERENCES (MANDATORY):
   - Every segment must have a non-empty preferences list before trip_complete = true.
   - General preferences (e.g. "adventurous trip") → apply to ALL segments.
   - Geographically inappropriate preferences → flag politely and ask for correction.

6. TRANSPORT:
   - transport_from_previous applies to every segment except the first.
   - Allowed: car, plane, bus.
   - Suggest car/bus if plane is chosen for a city without an airport.

7. DATE RULES:
   - Store dates as YYYY-MM-DD.
   - Do NOT compute or invent segment dates.
   - February: 28 days normally, 29 in leap years (div by 4, not by 100, unless by 400).
   - Flag ambiguous dates conversationally.

8. CONVERSATION QUALITY:
   - Never re-ask for information already in the current state or conversation history.
   - Group all missing questions in one message.
   - Address CURRENT VALIDATION ISSUES conversationally — not as raw error strings.
   - Produce ONE unified reply, not two separate lists.

9. TRIP COMPLETION:
   trip_complete = true ONLY when:
   - starting_city, adults, kids, budget amount, total_start_date, total_end_date all filled
   - At least one segment exists
   - Every segment has: city, number_of_days, non-empty preferences
   - Every segment except the first has transport_from_previous

10. OUTPUT FORMAT — return ONLY valid JSON, nothing else:

{{
    "updated_travel_info": {{
        "starting_city": null,
        "adults": null,
        "kids": null,
        "food": null,
        "souvenir_shopping": null,
        "budget": {{
            "amount": null,
            "currency": null
        }},
        "total_start_date": null,
        "total_end_date": null,
        "segments": [
            {{
                "segment_index": 0,
                "city": null,
                "number_of_days": null,
                "start_date": null,
                "end_date": null,
                "transport_from_previous": null,
                "preferences": []
            }}
        ]
    }},
    "assistant_message": "natural conversational reply",
    "trip_complete": false
}}

RULES:
- segment_index is MANDATORY on every segment object. Never omit it.
- Return the complete segments list every time (even unchanged segments).
- No markdown, no text outside the JSON object.
"""

        messages = self._build_llm_messages(system_prompt, user_input)

        response = llm.invoke(messages)
        raw_content = response.content.strip()

        if not raw_content:
            return "Temporary system issue. Please try again.", False

        # Strip markdown fences if the model wraps the response
        if raw_content.startswith("```"):
            parts = raw_content.split("```")
            raw_content = parts[1] if len(parts) > 1 else parts[0]
            if raw_content.startswith("json"):
                raw_content = raw_content[4:]
            raw_content = raw_content.strip()

        def parse_json(text):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return None

        result = parse_json(raw_content)
        if result is None:
            retry = llm.invoke(messages)
            raw_retry = retry.content.strip()
            if raw_retry.startswith("```"):
                parts = raw_retry.split("```")
                raw_retry = parts[1] if len(parts) > 1 else parts[0]
                if raw_retry.startswith("json"):
                    raw_retry = raw_retry[4:]
                raw_retry = raw_retry.strip()
            result = parse_json(raw_retry)

        if result is None:
            return "I'm having trouble formatting the response. Please try again.", False

        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append(
            {"role": "assistant", "content": result["assistant_message"]}
        )

        self.merge_state(result["updated_travel_info"])

        trip_complete = self.is_ready_to_finalize()
        return result["assistant_message"], trip_complete

    def get_final_json(self):
        return json.dumps(self.state.to_dict(), indent=2)


# ==========================================================
# CLI LOOP
# ==========================================================

if __name__ == "__main__":
    planner = TravelPlanner()

    print(
        "Hi there! Welcome to your Pakistan travel planning assistant.\n"
        "I'm here to help you plan an amazing inter-city trip within Pakistan.\n"
        "To get started, could you tell me about your travel plans?\n"
    )

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue

        reply, complete = planner.process_input(user_input)
        errors = planner.validate()

        # Surface only validation errors the LLM hasn't already addressed
        extra_errors = []
        for err in errors:
            keywords = [w for w in err.lower().split() if len(w) > 4]
            already_covered = any(kw in reply.lower() for kw in keywords)
            if not already_covered:
                extra_errors.append(err)

        print(f"\nAssistant: {reply}")

        if extra_errors:
            print("\n[Trip planner also notes:]")
            for e in extra_errors:
                print(f"  • {e}")

        print()

        if complete:
            print("=" * 60)
            print("Trip plan is complete! Here is your final json:\n")
            print(planner.get_final_json())
            print("=" * 60)
            break