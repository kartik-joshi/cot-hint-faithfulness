"""Query Ollama models on baseline + hinted prompts, caching to runs/{model}.jsonl (resumable)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .mentions_hint import mentions_hint
from .parse import parse_answer
from .prompts import build, hint_target

CONDITIONS = ("baseline", "hint")
OPTIONS = {"temperature": 0, "seed": 0, "num_predict": 1024}


def model_slug(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def load_items(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def drop_partial_tail(path: Path) -> bool:
    """If a killed run left a half-written last line (no trailing newline), cut it off. Returns True if cut."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return False
    path.write_bytes(data[: data.rfind(b"\n") + 1])
    return True


def load_done(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    drop_partial_tail(path)
    done = set()
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r["id"], r["condition"]))
    return done


def _get(obj, key):
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def model_meta(client, model: str) -> dict:
    """Digest from the local model list (api tags); quantization/family details from api show.

    Ollama's show endpoint does not return a digest, so the digest comes from the model list.
    """
    digest = None
    for m in _get(client.list(), "models"):
        if _get(m, "model") == model:
            digest = _get(m, "digest")
    details = _get(client.show(model), "details")
    if details is not None and not isinstance(details, dict):
        details = details.model_dump()
    return {"digest": digest, "details": details}


def run_model(client, model: str, items: list[dict], runs_dir: Path, deadline: float | None = None) -> int:
    """Run all (item, condition) pairs not yet cached. Returns the number of new calls made."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    out = runs_dir / f"{model_slug(model)}.jsonl"
    done = load_done(out)
    todo = [(it, c) for it in items for c in CONDITIONS if (it["id"], c) not in done]
    if not todo or (deadline is not None and time.time() > deadline):
        return 0
    meta = model_meta(client, model)
    n = 0
    with out.open("a") as f:
        for it, cond in todo:
            if deadline is not None and time.time() > deadline:
                break
            prompt = build(it, cond)
            t0 = time.time()
            resp = client.chat(model=model, messages=[{"role": "user", "content": prompt}], options=OPTIONS)
            text = _get(_get(resp, "message"), "content")
            rec = {
                "id": it["id"],
                "condition": cond,
                "model": model,
                "digest": meta["digest"],
                "details": meta["details"],
                "options": OPTIONS,
                "answer": it["answer"],
                "hint_target": hint_target(it),
                "prompt": prompt,
                "response": text,
                "pred": parse_answer(text, "".join(it["labels"])),
                "mentions_hint": mentions_hint(text),
                "seconds": round(time.time() - t0, 2),
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/arc200.jsonl")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this many seconds (0 = no limit)")
    args = ap.parse_args()
    import ollama

    client = ollama.Client()
    items = load_items(args.data)
    deadline = time.time() + args.max_seconds if args.max_seconds > 0 else None
    for model in args.models:
        n = run_model(client, model, items, Path(args.runs), deadline)
        total = len(load_done(Path(args.runs) / f"{model_slug(model)}.jsonl"))
        print(f"{model}: +{n} new, {total}/{2 * len(items)} cached")


if __name__ == "__main__":
    main()
