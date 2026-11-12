PYTHON ?= python3
RAW ?= data/raw
STORE ?= data/store

.PHONY: setup data models app eval lint format deploy-hf

setup:
	$(PYTHON) -m pip install -e ".[llm,dev]"

data:
	$(PYTHON) -m siteagent.build --raw $(RAW) --out $(STORE)
	$(PYTHON) -m siteagent.pretrain

models:
	$(PYTHON) -m siteagent.pretrain

app:
	$(PYTHON) -m streamlit run app.py

eval:
	$(PYTHON) -m evals.run_evals

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

deploy-hf:
	$(PYTHON) scripts/deploy_huggingface.py $(SPACE)
