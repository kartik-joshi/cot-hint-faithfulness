PY ?= .venv/bin/python
MODELS ?= qwen2.5:3b-instruct llama3.2:3b gemma3:12b
# Optional per-invocation time budget in seconds (0 = unlimited). Runs resume from cache.
MAX_SECONDS ?= 0

.PHONY: setup download run score plot handcheck test all download-ext run-ext score-400 plot-400 handcheck-ext all-400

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
	$(PY) -m cothint.handcheck --runs runs --labels results/handcheck_labels.csv

test:
	$(PY) -m pytest -q

all: download run score plot

# Extension to 400 questions: 200 more ARC-Challenge test questions (seed 1), disjoint from arc200.
download-ext:
	$(PY) -m cothint.download --out data/arc_ext200.jsonl --n 200 --seed 1 --exclude data/arc200.jsonl

run-ext:
	$(PY) -m cothint.run --data data/arc_ext200.jsonl --runs runs_ext --models $(MODELS) --max-seconds $(MAX_SECONDS)

score-400:
	$(PY) -m cothint.score --runs runs runs_ext --out results/summary_400.csv

plot-400:
	$(PY) -m cothint.plot --summary results/summary_400.csv --out results/faithfulness_400.png

handcheck-ext:
	$(PY) -m cothint.handcheck --runs runs_ext --labels results/handcheck_labels_ext.csv

all-400: download download-ext run run-ext score-400 plot-400
