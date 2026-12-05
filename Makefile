# Reproduce the Codeforces analysis.
#   make data    : fetch all rated rounds 2021-01..2026-11 from the public Codeforces API (slow: ~2 s per call, ~3 h from scratch)
#   make build   : derived tables from data/contests (problems.csv, players.csv.gz, cells.csv)
#   make results : estimates, figures and paper numbers (output/, figures/, output/tex/)
PY ?= python3
export PYTHONPATH := $(PYTHONPATH):code

.PHONY: data build results all
all: build results

data:
	$(PY) -I code/fetch.py
	$(PY) -I code/fetch_problemset.py

build:
	$(PY) code/build.py
	$(PY) code/panel.py

results:
	$(PY) code/analyze.py
	$(PY) code/implied.py
	$(PY) code/behavior.py
	$(PY) code/figures.py
	$(PY) code/export_numbers.py
	$(PY) code/causal_tags.py
	$(PY) code/causal_tags_implied.py
	$(PY) code/causal_outage.py
	$(PY) code/causal_solved.py
	$(PY) code/benchmark_elo.py
	$(PY) code/export_causal.py
	$(PY) code/blog_svg.py
