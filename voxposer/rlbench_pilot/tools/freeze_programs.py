"""Save exact prompt-to-program pairs from one model trace for a paired rerun."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from local_llm import extract_code


def fingerprint(kwargs: dict) -> str:
    return hashlib.sha256(json.dumps(kwargs, sort_keys=True).encode()).hexdigest()


def freeze(trace: Path) -> dict:
    raw = trace.read_bytes()
    programs = {}
    models = set()
    settings = set()
    for line in raw.splitlines():
        row = json.loads(line)
        if row.get("error") or "content" not in row:
            continue
        request = row["request"]
        models.add(request["model"])
        settings.add((request["temperature"], request["max_tokens"]))
        key = fingerprint(request)
        program = extract_code(row["content"])
        if key in programs and programs[key] != program:
            raise ValueError("Conflicting completions for the same request")
        programs[key] = program
    if len(models) != 1 or len(settings) != 1:
        raise ValueError("Expected one model and one set of decoding parameters")
    temperature, max_tokens = settings.pop()
    return dict(model=models.pop(), temperature=temperature, max_tokens=max_tokens,
                trace_sha256=hashlib.sha256(raw).hexdigest(),
                programs=programs)


def install_replay(lmps: dict, bundle: dict) -> None:
    """Replay only exact generation requests. A cache miss fails the episode."""
    def reply(**kwargs):
        return bundle["programs"][fingerprint(kwargs)]
    for lmp in lmps.values():
        lmp._cached_api_call = reply


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(freeze(args.trace), stream, indent=2)
        stream.write("\n")
