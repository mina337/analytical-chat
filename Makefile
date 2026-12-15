PYTHON ?= python3
REGION ?= cdmx

.PHONY: setup fetch-dfw fetch-cdmx-sites data models app datachat demos eval eval-sites eval-datachat lint format deploy-hf deploy-page demo-use-cases

setup:
	$(PYTHON) -m pip install -e ".[llm,dev]"

# Downloads Dallas–Fort Worth's public inputs into data/raw/dfw, incl. the infrastructure layers (needs open internet).
fetch-dfw:
	$(PYTHON) -m pip install -q overturemaps 2>/dev/null || uv pip install -q --python $(PYTHON) overturemaps
	$(PYTHON) scripts/fetch_dfw.py

# Downloads Mexico City's warehouse and data-center layers into data/raw/infrastructure (Overture, PeeringDB, Atlas de Riesgos).
fetch-cdmx-sites:
	$(PYTHON) -m pip install -q overturemaps 2>/dev/null || uv pip install -q --python $(PYTHON) overturemaps
	$(PYTHON) scripts/fetch_cdmx_sites.py

# Any region: make data REGION=dfw (raw files in data/raw/<region>, Mexico City's in data/raw).
data:
	$(PYTHON) -m siteagent.build --region $(REGION)
	$(PYTHON) -m siteagent.pretrain --region $(REGION)

models:
	$(PYTHON) -m siteagent.pretrain --region $(REGION)

app:
	$(PYTHON) -m streamlit run app.py

datachat:
	$(PYTHON) -m streamlit run datachat_app.py

# Serves docs/demo over http: interactive maps don't load from file:// pages.
demos:
	@echo "Open http://localhost:8000/examples/datachat_map_views.html"
	$(PYTHON) -m http.server 8000 --directory docs/demo

eval:
	$(PYTHON) -m evals.run_evals --region $(REGION)

# Mexico City's warehouse and data-center use cases (its retail questions stay in make eval).
eval-sites:
	$(PYTHON) -m evals.run_evals --region cdmx --suite sites

eval-datachat:
	$(PYTHON) -m evals.datachat_evals

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

deploy-hf:
	$(PYTHON) scripts/deploy_huggingface.py $(SPACE)

# Static page of every site-selection use case in every region with a site grid: docs/demo/use_cases.html
demo-use-cases:
	$(PYTHON) scripts/build_use_case_demo.py

# Free static Space with one page (default: the map examples): make deploy-page SPACE=<username>/<space-name> [PAGE=path.html]
deploy-page:
	$(PYTHON) scripts/deploy_static_page.py $(SPACE) $(PAGE)
