import argparse
import configparser
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_MODEL = "gemini-3.0-flash"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".git").exists():
            return candidate
    return start


def load_gemini_api_key(account_ini: Path) -> str:
    parser = configparser.ConfigParser()
    parser.read(account_ini, encoding="utf-8")
    if not parser.has_section("GLOBAL"):
        raise RuntimeError(f"Missing [GLOBAL] section in {account_ini}")
    if not parser.has_option("GLOBAL", "gemini"):
        raise RuntimeError(f"Missing 'gemini' key in [GLOBAL] section of {account_ini}")
    api_key = parser.get("GLOBAL", "gemini").strip()
    if not api_key:
        raise RuntimeError(f"Empty Gemini API key in {account_ini}")
    return api_key


def mask_key(api_key: str) -> str:
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}...{api_key[-4:]}"


def request_chat_completion(api_key: str, model: str, timeout: float) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a connectivity check assistant."},
            {"role": "user", "content": "Reply with exactly PONG"},
        ],
        "max_tokens": 16,
        "temperature": 0,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Gemini API connectivity via OpenAI-compatible endpoint.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout seconds")
    parser.add_argument(
        "--account-ini",
        type=Path,
        default=None,
        help="Path to account.ini (default: repo_root/account.ini)",
    )
    args = parser.parse_args()

    repo_root = find_repo_root(Path(__file__).resolve())
    account_ini = args.account_ini or (repo_root / "account.ini")
    if not account_ini.exists():
        print(f"[FAIL] account.ini not found: {account_ini}", file=sys.stderr)
        return 2

    try:
        api_key = load_gemini_api_key(account_ini)
        print(f"[INFO] Using account file: {account_ini}")
        print(f"[INFO] Gemini key: {mask_key(api_key)}")
        print(f"[INFO] Endpoint: {BASE_URL}")
        print(f"[INFO] Model: {args.model}")
        result = request_chat_completion(api_key=api_key, model=args.model, timeout=args.timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"[FAIL] HTTP {exc.code}: {exc.reason}", file=sys.stderr)
        print(body[:1000], file=sys.stderr)
        return 3
    except urllib.error.URLError as exc:
        print(f"[FAIL] Network error: {exc}", file=sys.stderr)
        return 4
    except Exception as exc:  # pragma: no cover - smoke script
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5

    choices = result.get("choices") or []
    content = ""
    if choices:
        message = choices[0].get("message") or {}
        content = str(message.get("content", ""))
    usage = result.get("usage") or {}

    print("[PASS] Gemini OpenAI-compatible API reachable")
    print(f"[INFO] Response content: {content!r}")
    if usage:
        print(f"[INFO] Usage: prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
