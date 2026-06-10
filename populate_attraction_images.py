"""
populate_attraction_images.py

Reads the `Attractions` table in Supabase, finds every row where
`pics collected` = 'done', lists all .webp images in the matching
storage folder, and inserts rows into `attraction_images`.

"""

import os
import sys
import uuid
from dotenv import load_dotenv
from supabase import create_client, Client

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")  # use service_role here
BUCKET_NAME:  str = "places-media"

# Column names in your `Attractions` table
COL_ID             = "id"
COL_PIC_COLLECTED  = "pics_collected"   # value checked: "done"
COL_FOLDER_PATH    = "folder_path"     # e.g. "Gilgit-Baltistan/Attabad lake"

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_supabase_client() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        sys.exit(
            "ERROR: SUPABASE_URL and SUPABASE_KEY must be set as environment "
            "variables or in a .env file."
        )
    return create_client(SUPABASE_URL, SUPABASE_KEY)


def list_images_in_folder(supabase: Client, folder_path: str) -> list[str]:
    """
    Returns a list of public URLs for every .webp file found directly
    inside `folder_path` inside BUCKET_NAME.
    """
    # Strip leading/trailing slashes so storage paths stay clean
    folder_path = folder_path.strip("/")

    response = supabase.storage.from_(BUCKET_NAME).list(folder_path)

    # response is a list of file/folder metadata dicts
    if not response:
        return []

    urls = []
    for item in response:
        name: str = item.get("name", "")
        # Skip sub-folders (no extension) and non-webp files
        if not name.lower().endswith(".webp"):
            continue

        file_path = f"{folder_path}/{name}"
        public_url = (
            supabase.storage.from_(BUCKET_NAME).get_public_url(file_path)
        )
        urls.append(public_url)

    return urls


def already_inserted(supabase: Client, place_id: str) -> set[str]:
    """
    Returns the set of image_urls already in attraction_images for this
    place_id so we can skip duplicates on re-runs.
    """
    response = (
        supabase.table("attraction_images")
        .select("image_url")
        .eq("attraction_id", place_id)
        .execute()
    )
    return {row["image_url"] for row in (response.data or [])}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    supabase = get_supabase_client()

    print("Fetching attractions where pics collected = 'done' …")

    # Fetch only rows that are ready
    attractions_response = (
        supabase.table("Attractions")
        .select(f"{COL_ID}, {COL_PIC_COLLECTED}, {COL_FOLDER_PATH}")
        .eq(COL_PIC_COLLECTED, "done")
        .execute()
    )

    attractions = attractions_response.data or []
    print(f"Found {len(attractions)} attraction(s) marked as done.\n")

    total_inserted   = 0
    total_skipped    = 0
    total_no_images  = 0

    for attraction in attractions:
        place_id    = attraction[COL_ID]
        folder_path = attraction.get(COL_FOLDER_PATH)

        if not folder_path:
            print(f"  [SKIP] place_id={place_id} — folder_path is empty.")
            total_skipped += 1
            continue

        print(f"  Processing place_id={place_id}  folder='{folder_path}'")

        # List images from storage
        image_urls = list_images_in_folder(supabase, folder_path)

        if not image_urls:
            print(f"    ⚠  No .webp images found in '{folder_path}'. Skipping.")
            total_no_images += 1
            continue

        # Avoid duplicate inserts on re-runs
        existing_urls = already_inserted(supabase, place_id)

        rows_to_insert = [
            {"id": str(uuid.uuid4()), "image_url": url, "attraction_id": place_id}
            for url in image_urls
            if url not in existing_urls
        ]

        if not rows_to_insert:
            print(f"    ✓  All {len(image_urls)} image(s) already in DB. Nothing to insert.")
            continue

        # Batch insert
        insert_response = (
            supabase.table("attraction_images")
            .insert(rows_to_insert)
            .execute()
        )

        inserted_count = len(insert_response.data or [])
        total_inserted += inserted_count
        print(
            f"    ✓  Inserted {inserted_count} image(s) "
            f"(skipped {len(image_urls) - inserted_count} duplicate(s))."
        )

    print("\n── Summary ──────────────────────────────────────")
    print(f"  Total images inserted : {total_inserted}")
    print(f"  Attractions skipped   : {total_skipped}  (missing folder_path)")
    print(f"  Attractions with no   : {total_no_images} images found in bucket")
    print("─────────────────────────────────────────────────")


if __name__ == "__main__":
    main()