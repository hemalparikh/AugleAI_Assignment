
"""
Augle AI Assignment
File: src/collect_and_annotate.py

Collects industrial robotic arm images from Wikimedia Commons.
Stores image metadata and source/license information.
"""

import hashlib
import json
import time
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_ROOT / "data" / "images"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

TARGET_IMAGES = 150
MIN_IMAGE_WIDTH = 640
MIN_IMAGE_HEIGHT = 480

SEARCH_QUERIES = [
    "industrial robot arm factory",
    "robotic welding arm",
    "KUKA industrial robot arm",
    "ABB industrial robot arm",
    "FANUC robotic arm",
    "robot arm automotive assembly line",
    "industrial robotic manipulator",
    "factory automation robot arm",
]

API_URL = "https://commons.wikimedia.org/w/api.php"

# Wikimedia requests should identify the application.
USER_AGENT = (
    "AugleAIAssignment/1.0 "
    "(educational computer vision project)"
)

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# HTTP Session
# --------------------------------------------------

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


# --------------------------------------------------
# Utility Functions
# --------------------------------------------------

def calculate_sha256(file_path):
    """Calculate SHA256 hash to identify duplicate images."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()



def search_images(queries, limit):
    """Search Wikimedia Commons using multiple specific queries."""

    image_titles = []
    seen_titles = set()

    for query in queries:
        print(f"\nSearching for: {query}")

        offset = None
        query_count = 0

        while query_count < limit:
            params = {
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": query,
                "srnamespace": 6,
                "srlimit": 20,
            }

            if offset:
                params["sroffset"] = offset

            success = False

            for attempt in range(5):
                try:
                    response = session.get(
                        API_URL,
                        params=params,
                        timeout=60,
                    )

                    if response.status_code == 429:
                        wait_seconds = min(
                            30 * (2 ** attempt), 180
                        )

                        print(
                            f"Rate limited. "
                            f"Waiting {wait_seconds} seconds..."
                        )

                        time.sleep(wait_seconds)
                        continue

                    response.raise_for_status()

                    data = response.json()

                    if "error" in data:
                        print("API error:", data["error"])
                        time.sleep(10)
                        continue

                    success = True
                    break

                except requests.RequestException as error:
                    wait_seconds = min(
                        10 * (2 ** attempt), 120
                    )

                    print(
                        f"Search request failed: {error}. "
                        f"Waiting {wait_seconds} seconds..."
                    )

                    time.sleep(wait_seconds)

            if not success:
                print(f"Skipping query batch for: {query}")
                break

            results = data.get(
                "query", {}
            ).get("search", [])

            if not results:
                break

            for result in results:
                title = result["title"]

                if title not in seen_titles:
                    seen_titles.add(title)
                    image_titles.append(title)
                    query_count += 1

            offset = data.get(
                "continue", {}
            ).get("sroffset")

            if not offset:
                break

            time.sleep(5)

        print(
            f"Unique candidates for this search: "
            f"{query_count}"
        )

    print(
        f"\nTotal unique candidate image files: "
        f"{len(image_titles)}"
    )

    return image_titles




def get_image_metadata(titles):
    """Retrieve image metadata with rate-limit handling."""

    metadata = []

    # Smaller batches reduce the load on Wikimedia's API.
    batch_size = 5

    for start in range(0, len(titles), batch_size):
        batch = titles[start:start + batch_size]

        params = {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "titles": "|".join(batch),
            "iiprop": "url|size|extmetadata",
            "iiurlwidth": 1280,
        }

        success = False

        for attempt in range(6):
            try:
                response = session.get(
                    API_URL,
                    params=params,
                    timeout=60,
                )

                if response.status_code == 429:
                    retry_after = response.headers.get(
                        "Retry-After"
                    )

                    wait_seconds = (
                        int(retry_after)
                        if retry_after and retry_after.isdigit()
                        else min(15 * (2 ** attempt), 120)
                    )

                    print(
                        f"Wikimedia rate limit reached. "
                        f"Waiting {wait_seconds} seconds..."
                    )

                    time.sleep(wait_seconds)
                    continue

                response.raise_for_status()

                data = response.json()

                # Wikimedia may report API-level errors
                # inside a successful HTTP response.
                if "error" in data:
                    print("API error:", data["error"])
                    time.sleep(min(5 * (2 ** attempt), 60))
                    continue

                pages = data.get(
                    "query", {}
                ).get("pages", {})

                for page in pages.values():
                    image_info = page.get("imageinfo", [])

                    if not image_info:
                        continue

                    info = image_info[0]
                    extmetadata = info.get(
                        "extmetadata", {}
                    )

                    metadata.append({
                        "title": page.get("title"),
                        "download_url": info.get(
                            "thumburl", info.get("url")
                        ),
                        "original_url": info.get("url"),
                        "width": info.get("width"),
                        "height": info.get("height"),
                        "license": extmetadata.get(
                            "LicenseShortName", {}
                        ).get("value", "Unknown"),
                        "artist": extmetadata.get(
                            "Artist", {}
                        ).get("value", "Unknown"),
                        "source": "Wikimedia Commons",
                    })

                success = True
                break

            except requests.RequestException as error:
                wait_seconds = min(
                    5 * (2 ** attempt), 60
                )

                print(
                    f"Metadata request failed: {error}. "
                    f"Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)

        if not success:
            print(
                f"Skipping metadata batch starting at "
                f"image {start + 1} after retries."
            )

        # Respect Wikimedia's API request rate.
        time.sleep(3)

        print(
            f"Metadata progress: "
            f"{min(start + batch_size, len(titles))}"
            f"/{len(titles)}"
        )

    return metadata



def download_image(item, index, seen_hashes):
    """Download and validate an image."""

    image_url = item["download_url"]

    try:
        response = session.get(
            image_url,
            timeout=60,
        )

        response.raise_for_status()

        filename = f"robotic_arm_{index:04d}.jpg"
        file_path = IMAGE_DIR / filename

        with open(file_path, "wb") as file:
            file.write(response.content)

        with Image.open(file_path) as image:
            image.verify()

        with Image.open(file_path) as image:
            width, height = image.size

        if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
            file_path.unlink(missing_ok=True)
            print(f"Skipped low-resolution image: {filename}")
            return None

        image_hash = calculate_sha256(file_path)

        if image_hash in seen_hashes:
            file_path.unlink(missing_ok=True)
            print(f"Skipped duplicate image: {filename}")
            return None

        seen_hashes.add(image_hash)

        item["filename"] = filename
        item["sha256"] = image_hash
        item["actual_width"] = width
        item["actual_height"] = height

        print(
            f"Downloaded {filename} "
            f"({width}x{height})"
        )

        return item

    except (
        requests.RequestException,
        UnidentifiedImageError,
        OSError,
    ) as error:

        print(f"Download failed: {error}")
        return None


# --------------------------------------------------
# Main Collection Pipeline
# --------------------------------------------------

def collect_dataset():
    """Collect and save the image dataset."""

    print("=" * 60)
    print("AUGLE AI - INDUSTRIAL ROBOTIC ARM DATASET")
    print("=" * 60)

    titles = search_images(
    SEARCH_QUERIES,
    100,
    )

    metadata = get_image_metadata(titles)

    # Preserve existing verified images and avoid duplicates.
    filtered_metadata_path = (
        RAW_DIR / "filtered_metadata.json"
    )

    collected_images = []
    seen_hashes = set()

    if filtered_metadata_path.exists():
        with open(
            filtered_metadata_path,
            "r",
            encoding="utf-8",
        ) as file:
            collected_images = json.load(file)

        for item in collected_images:
            image_hash = item.get("sha256")

            if image_hash:
                seen_hashes.add(image_hash)

    print(
        f"Existing verified images: "
        f"{len(collected_images)}"
    )

    for item in metadata:

        if len(collected_images) >= TARGET_IMAGES:
            break

        result = download_image(
            item,
            len(collected_images) + 1,
            seen_hashes,
        )

        if result:
            collected_images.append(result)

        time.sleep(1)

    metadata_path = RAW_DIR / "dataset_metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            collected_images,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETED")
    print("=" * 60)

    print(f"Images collected: {len(collected_images)}")
    print(f"Target images: {TARGET_IMAGES}")
    print(f"Image directory: {IMAGE_DIR}")
    print(f"Metadata file: {metadata_path}")

    if len(collected_images) < TARGET_IMAGES:
        print(
            "\nWARNING: Target not reached. "
            "Try running the script again or broadening "
            "the search query."
        )


if __name__ == "__main__":
    collect_dataset()
