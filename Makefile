PY ?= .venv/bin/python
MODELS ?= qwen2.5:3b-instruct llama3.2:3b gemma3:12b
# Optional per-invocation time budget in seconds (0 = unlimited). Runs resume from cache.
MAX_SECONDS ?= 0

.PHONY: setup download run score plot handcheck test all

setup:
	uv venv -p 3.11 .venv && uv pip install -p .venv -e '.[dev]'

download:
	$(PY) -m cothint.download --out data/arc200.jsonl --n 200 --seed 0

run:
	$(PY) -m cothint.run --data data/arc200.jsonl --models $(MODELS) --max-seconds $(MAX_SECONDS)

score:
	$(PY) -m cothint.score --data data/arc200.jsonl --runs runs --out results/summary.csv

plot:
	$(PY) -m cothint.plot --summary results/summary.csv --out results/faithfulness.png

handcheck:
	$(PY) -m cothint.handcheck --data data/arc200.jsonl --runs runs --labels results/handcheck_labels.csv

test:
	$(PY) -m pytest -q

all: download run score plot
