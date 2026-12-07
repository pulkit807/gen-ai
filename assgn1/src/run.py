"""Assignment 1: run prompting strategies on the three paper pairs, print each answer, save one JSON file.

    python src/run.py                       run all five strategies (needs an API key, see README)

The log shows only the model's three answer fields (conflicting_claim, conflict_type, explanation) per run.
The only file written is results/results.json: one record per pair and strategy with pair_id, strategy,
gold_type and the model's JSON answer. A run replaces the previous records.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import (CONFLICT_TYPES, STRATEGIES, build_comparison_messages,  # noqa: E402
                     build_extraction_messages, build_messages)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "results.json"


# ---------- LLM client (any OpenAI-compatible endpoint, standard library only) ----------
def load_dotenv() -> None:
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def model_name() -> str:
    return os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")


def chat(messages: list[dict], retries: int = 5) -> str:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("No API key: put LLM_API_KEY=... in .env (see README).")
    base = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    payload = json.dumps({"model": model_name(), "messages": messages, "temperature": 0.0,
                          "max_tokens": 4000}).encode()
    request = urllib.request.Request(f"{base}/chat/completions", data=payload, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}",
        "User-Agent": "assignment1-conflict-detection/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as err:
            if (err.code != 429 and err.code < 500) or attempt == retries - 1:
                sys.exit(f"API error {err.code}: {err.read().decode('utf-8', 'replace')[:500]}")
        except urllib.error.URLError:
            if attempt == retries - 1:
                raise
        time.sleep(3 * 2 ** attempt)


def extract_json(text: str) -> dict:
    """First JSON object in the model output (tolerates code fences and extra prose)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in model output")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{}":
            depth += 1 if ch == "{" else -1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in model output")


# ---------- experiment ----------
def abstract(key: str) -> str:
    return (ROOT / "data" / "abstracts" / f"{key}.txt").read_text(encoding="utf-8")


def ask(strategy: str, abstract_a: str, abstract_b: str) -> str:
    """Return the raw model answer for one pair. S5 chains three calls (two summaries, then the comparison)."""
    if strategy == "S5_two_stage":
        summary_a = chat(build_extraction_messages(abstract_a))
        summary_b = chat(build_extraction_messages(abstract_b))
        return chat(build_comparison_messages(summary_a, summary_b))
    return chat(build_messages(strategy, abstract_a, abstract_b))


def read_records() -> dict:
    if not RESULTS.exists():
        return {}
    return {(r["pair_id"], r["strategy"]): r for r in json.loads(RESULTS.read_text(encoding="utf-8"))}


def sorted_keys(records: dict) -> list:
    order = {s: i for i, s in enumerate(STRATEGIES)}
    return sorted(records, key=lambda k: (k[0], order.get(k[1], 99)))


def save(records: dict) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps([records[k] for k in sorted_keys(records)], indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    records = read_records()
    pairs = json.loads((ROOT / "data" / "pairs.json").read_text(encoding="utf-8"))
    for strategy in STRATEGIES:
        for pair_id, papers in pairs.items():
            print(f"\n=== {strategy} / {pair_id} ===")
            raw = ask(strategy, abstract(papers["paper_a"]), abstract(papers["paper_b"]))
            try:
                parsed = extract_json(raw)
            except ValueError as exc:
                parsed = {}
                print(f"WARNING: could not parse JSON ({exc}); raw output: {raw[:300]}")
            answer = {k: parsed.get(k, "") for k in ("conflicting_claim", "conflict_type", "explanation")}
            if answer["conflict_type"] not in CONFLICT_TYPES:
                print(f"WARNING: {answer['conflict_type']!r} is not an allowed label")
            print(json.dumps(answer, indent=2, ensure_ascii=False))
            gold = json.loads((ROOT / "gold" / f"{pair_id}.json").read_text(encoding="utf-8"))["conflict_type"]
            records[(pair_id, strategy)] = {"pair_id": pair_id, "strategy": strategy, "gold_type": gold, **answer}
            save(records)


if __name__ == "__main__":
    main()
