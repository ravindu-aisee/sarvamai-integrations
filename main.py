import mimetypes
import os
import sys
import time
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("SARVAM_API_KEY")
IMAGE_PATH = "images/pants.jpeg"
PROMPT_TYPE = "describe_image"
LANGUAGE = None

PROMPT_TYPES = [
    "default_ocr",
    "table_to_html",
    "table_to_markdown",
    "chart_to_markdown",
    "chart_to_json",
    "describe_image",
    "caption_en",
    "caption_in",
    "extract_as_markdown",
]

LANGUAGES = [
    "hi-IN", "en-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "mr-IN", "or-IN",
    "pa-IN", "ta-IN", "te-IN", "ur-IN", "as-IN", "bodo-IN", "doi-IN", "ks-IN",
    "kok-IN", "mai-IN", "mni-IN", "ne-IN", "sa-IN", "sat-IN", "sd-IN",
]


def main():
    print(f"prompt_types: {', '.join(PROMPT_TYPES)}")
    print(f"languages:    {', '.join(LANGUAGES)}")
    print()

    with open(IMAGE_PATH, "rb") as f:
        image_bytes = f.read()

    filename = os.path.basename(IMAGE_PATH)
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    multipart = [
        ("file", (filename, image_bytes, content_type)),
        ("prompt_type", (None, PROMPT_TYPE)),
    ]
    if LANGUAGE:
        multipart.append(("language", (None, LANGUAGE)))

    t0 = time.perf_counter()
    response = requests.post(
        "https://api.sarvam.ai/vision",
        headers={"API-Subscription-Key": API_KEY},
        files=multipart,
        timeout=60,
    )
    elapsed = time.perf_counter() - t0

    print(f"Status: {response.status_code}")
    print(f"Inference time: {elapsed:.3f}s")
    if response.ok:
        import json
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    else:
        print(response.text)
        sys.exit(1)


if __name__ == "__main__":
    main()