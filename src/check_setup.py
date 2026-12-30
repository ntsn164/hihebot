"""Quick sanity check for Gemini API key, model access, and File Search Stores API."""

import sys
from google import genai
from src.config import get_api_key, get_model_name


def main() -> int:
    try:
        api_key = get_api_key()
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    model = get_model_name()
    client = genai.Client(api_key=api_key)

    print(f"Checking Gemini API with model '{model}'...")
    try:
        response = client.models.generate_content(
            model=model,
            contents="Reply with exactly: OK",
        )
        print(f"[OK] Model response: {(response.text or '').strip()}")
    except Exception as exc:
        print(f"[ERROR] Model check failed: {exc}", file=sys.stderr)
        return 1

    print("Checking File Search Stores API...")
    try:
        stores = list(client.file_search_stores.list())
        print(f"[OK] File Search Stores API accessible. Existing stores: {len(stores)}")
        for store in stores:
            print(f"  - {store.name} (display_name={store.display_name!r})")
    except Exception as exc:
        print(f"[ERROR] File Search Stores check failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
