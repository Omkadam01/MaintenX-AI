"""Docker Compose smoke test script (intended for local Docker or GitHub Actions CI)."""

from __future__ import annotations

import sys
import time
import urllib.request


def check(url: str, timeout: int = 5, retries: int = 12) -> None:
    for i in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                if r.status == 200:
                    print(f"[smoke] OK {r.status} -> {url}")
                    return
        except Exception as exc:
            print(f"[smoke] Retry {i}/{retries} for {url}: {exc}")
            time.sleep(3)
    raise RuntimeError(f"Smoke check failed after {retries} attempts: {url}")


def main() -> int:
    check("http://127.0.0.1:8000/health")
    check("http://127.0.0.1:8000/ready")
    check("http://127.0.0.1:8000/api/v1/assets")
    check("http://127.0.0.1:8000/metrics")
    check("http://127.0.0.1:3000/")
    print("[smoke] All Docker Compose smoke checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
