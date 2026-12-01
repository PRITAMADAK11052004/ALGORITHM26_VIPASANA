from __future__ import annotations

import sys

from bharosa.config import get_settings
from bharosa.sarvam_client import SarvamClient


def main() -> int:
    settings = get_settings()
    if not settings.sarvam_api_key:
        print("[error] SARVAM_API_KEY is missing. Add it to the .env file first.")
        return 1

    print(f"[test] Checking Sarvam API access with model: {settings.sarvam_model}")
    client = SarvamClient(
        api_key=settings.sarvam_api_key,
        model=settings.sarvam_model,
        max_tokens=min(settings.sarvam_max_tokens, 256),
        reasoning_effort="none",
        timeout=60,
    )
    try:
        result = client.generate(
            "Reply with exactly this text and nothing else: SARVAM_CONNECTION_OK"
        )
        print("[ok] Sarvam API connection successful.")
        print(f"[response] {result.text[:300]}")
        return 0
    except Exception as exc:
        print(f"[error] Sarvam API connection failed: {exc}")
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
