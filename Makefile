# =============================================================================
# Bengaluru Parking Congestion Intelligence — Makefile
# =============================================================================

.PHONY: help install pipeline validate test lint api dashboard docker benchmark clean

PYTHON := .venv/Scripts/python
PIP := uv pip

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install all dependencies
	$(PIP) install -r requirements.txt

pipeline: ## Run the data pipeline (raw CSV → parquet)
	$(PYTHON) -m src.data.pipeline

validate: ## Validate processed data integrity
	$(PYTHON) scripts/validate.py

test: ## Run full pytest suite
	$(PYTHON) -m pytest tests/ -v

lint: ## Run ruff linter
	$(PYTHON) -m ruff check src/ tests/ scripts/

api: ## Start FastAPI development server
	$(PYTHON) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard: ## Start Dash dashboard
	$(PYTHON) src/dashboard/app.py

docker: ## Build and start Docker container
	docker compose -f docker/docker-compose.yml up --build

benchmark: ## Run performance benchmarks
	$(PYTHON) scripts/benchmark.py

clean: ## Remove generated files and caches
	del /s /q __pycache__ 2>nul
	del /s /q .pytest_cache 2>nul
	del /s /q .ruff_cache 2>nul
