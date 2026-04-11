REGION_MAP = {
    "Hunza": "Gilgit",
    "Besham": "Gilgit",
    "Karakoram Highway": "Gilgit",

    "Shigar": "Skardu",
    "Basho Valley": "Skardu",

    "Rawalpindi": "Islamabad",
    "Margalla Hills": "Islamabad"
}

def map_to_city(location):
    return REGION_MAP.get(location, location)