.DEFAULT_GOAL := help
.PHONY: help install dev worker lint format typecheck test test-integration up down smoke migrate eval

UV ?= uv
COMPOSE ?= docker compose
# Server the integration tests create (and drop) throwaway databases on. Other targets read
# DATABASE_URL from the environment or .env like the service does.
TEST_DATABASE_URL ?= postgresql+asyncpg://rag:rag@localhost:5432/rag

help: ## Show available targets
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  %-18s %s\n", $$1, $$2}'

install: ## Create .venv with runtime and dev dependencies from uv.lock
	$(UV) sync --locked

dev: ## Run the API locally with auto-reload on :8000
	$(UV) run uvicorn rag_service.api.app:create_app --factory --reload --port 8000

worker: ## Run the ingestion worker locally
	$(UV) run python -m rag_service.worker

lint: ## Lint and check formatting
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Apply formatting and safe lint fixes
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck: ## Run mypy (strict)
	$(UV) run mypy

test: ## Run unit tests (no services needed)
	$(UV) run pytest -m "not integration"

test-integration: ## Run integration tests against TEST_DATABASE_URL (Postgres + pgvector)
	DATABASE_URL=$(TEST_DATABASE_URL) $(UV) run pytest -m integration

up: ## Build and start Postgres, Redis, migrations, API and worker
	$(COMPOSE) up -d --build

down: ## Stop the stack (data volumes are kept)
	$(COMPOSE) down

smoke: ## Upload, search and ask against the running stack (see scripts/smoke.sh)
	scripts/smoke.sh

migrate: ## Apply database migrations to DATABASE_URL
	$(UV) run alembic upgrade head

eval: migrate ## Run the BEIR SciFact retrieval eval (pass options with ARGS="...")
	$(UV) run python evals/run_retrieval_eval.py $(ARGS)
