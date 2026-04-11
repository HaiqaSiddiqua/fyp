import json
import re

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else None

def extract_event_with_llm(article, llm):

    prompt = f"""
    Extract structured disaster info from this news:

    ARTICLE:
    {article['title']} {article['description']}

    Return ONLY valid JSON:
    {{
      "event_type": "",
      "location": "",
      "date": "",
      "impact": "",
      "severity": ""
    }}
    """

    response = llm.invoke(prompt)

    try:
        raw = response.content

        clean_json = extract_json(raw)

        if clean_json:
            event = json.loads(clean_json)
            return event

        return None

    except Exception as e:
        print("JSON parsing failed:", e)
        return None