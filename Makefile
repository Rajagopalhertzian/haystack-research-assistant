# Haystack Research Assistant - Makefile
# Common development tasks

.PHONY: help install test lint format typecheck clean build up down logs shell db-migrate eval

# Default target
help:
	@echo "Haystack Research Assistant - Development Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install dependencies"
	@echo "  make install-dev      Install with dev dependencies"
	@echo "  make setup            Full setup (install + db + config)"
	@echo ""
	@echo "Development:"
	@echo "  make up               Start all services (docker-compose)"
	@echo "  make down             Stop all services"
	@echo "  make logs             View logs"
	@echo "  make shell            Shell into API container"
	@echo "  make db-migrate       Run database migrations"
	@echo "  make db-shell         PostgreSQL shell"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format           Format code (ruff)"
	@echo "  make lint             Lint code (ruff)"
	@echo "  make typecheck        Type check (mypy)"
	@echo "  make check            Run all quality checks"
	@echo ""
	@echo "Testing:"
	@echo "  make test             Run all tests"
	@echo "  make test-unit        Run unit tests"
	@echo "  make test-integration Run integration tests"
	@echo "  make test-cov         Run tests with coverage"
	@echo ""
	@echo "Evaluation:"
	@echo "  make eval             Run evaluation on golden dataset"
	@echo "  make eval-check       Check evaluation thresholds"
	@echo "  make eval-report      Generate HTML evaluation report"
	@echo ""
	@echo "Building:"
	@echo "  make build            Build Docker images"
	@echo "  make push             Push Docker images"
	@echo ""
	@echo "Deployment:"
	@echo "  make tf-init          Initialize Terraform"
	@echo "  make tf-plan          Plan Terraform changes"
	@echo "  make tf-apply         Apply Terraform changes"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean            Clean build artifacts"
	@echo "  make ollama-pull      Pull Ollama models"

# Variables
PYTHON := python3
PIP := pip
DOCKER_COMPOSE := docker-compose -f docker-compose.yml -f docker-compose.override.yml
TERRAFORM_DIR := terraform

# Setup
install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"

setup: install-dev
	cp -n .env.example .env || true
	$(MAKE) up
	sleep 10
	$(MAKE) db-migrate
	@echo "Setup complete! Run 'make test' to verify."

# Docker
up:
	$(DOCKER_COMPOSE) up -d

down:
	$(DOCKER_COMPOSE) down

down-v:
	$(DOCKER_COMPOSE) down -v

logs:
	$(DOCKER_COMPOSE) logs -f

logs-api:
	$(DOCKER_COMPOSE) logs -f api

logs-worker:
	$(DOCKER_COMPOSE) logs -f worker

shell:
	$(DOCKER_COMPOSE) exec api bash

shell-worker:
	$(DOCKER_COMPOSE) exec worker bash

# Database
db-migrate:
	$(DOCKER_COMPOSE) exec api alembic upgrade head

db-migrate-create:
	@read -p "Migration message: " msg; \
	$(DOCKER_COMPOSE) exec api alembic revision --autogenerate -m "$$msg"

db-shell:
	$(DOCKER_COMPOSE) exec postgres psql -U postgres -d haystack_research

db-reset:
	$(DOCKER_COMPOSE) exec postgres psql -U postgres -d haystack_research -c "DROP SCHEMA public CASCADE; CREATE SCHEMA public;"
	$(MAKE) db-migrate

# Code Quality
format:
	ruff format haystack_research tests

lint:
	ruff check haystack_research tests

lint-fix:
	ruff check --fix haystack_research tests

typecheck:
	mypy haystack_research

check: format lint typecheck
	@echo "All checks passed!"

# Testing
test:
	pytest tests -v --tb=short

test-unit:
	pytest tests/unit -v --tb=short

test-integration:
	pytest tests/integration -v --tb=short

test-cov:
	pytest tests --cov=haystack_research --cov-report=html --cov-report=term-missing

test-watch:
	pytest-watch tests

# Evaluation
eval:
	$(PYTHON) -m haystack_research.eval.run_eval

eval-check:
	$(PYTHON) -m haystack_research.eval.check_thresholds

eval-report:
	$(PYTHON) -m haystack_research.eval.generate_report

eval-compare:
	$(PYTHON) -m haystack_research.eval.compare_results

eval-publish:
	$(PYTHON) -m haystack_research.eval.publish_langfuse

# Building
build:
	docker build -f Dockerfile.api -t haystack-research-api:latest .
	docker build -f Dockerfile.worker -t haystack-research-worker:latest .

build-prod:
	docker build -f Dockerfile.api --target production -t haystack-research-api:prod .
	docker build -f Dockerfile.worker --target production -t haystack-research-worker:prod .

push:
	docker push haystack-research-api:latest
	docker push haystack-research-worker:latest

# Terraform
tf-init:
	cd $(TERRAFORM_DIR) && terraform init

tf-plan:
	cd $(TERRAFORM_DIR) && terraform plan -var="environment=production"

tf-apply:
	cd $(TERRAFORM_DIR) && terraform apply -var="environment=production"

tf-destroy:
	cd $(TERRAFORM_DIR) && terraform destroy -var="environment=production"

# Ollama
ollama-pull:
	ollama pull llama3.1:70b
	ollama pull llama3.1:8b
	ollama pull nomic-embed-text

ollama-list:
	ollama list

# Clean
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov
	rm -rf dist build *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# CI Simulation
ci: check test eval-check
	@echo "CI pipeline simulation complete!"

# Development workflow
dev: up
	@echo "Services started. API at http://localhost:8000"
	@echo "Grafana at http://localhost:3000 (admin/admin)"
	@echo "Prometheus at http://localhost:9090"
	@echo "Flower at http://localhost:5555"
	@echo "Qdrant at http://localhost:6333"

# Quick test of the research pipeline
test-research:
	curl -X POST http://localhost:8000/api/v1/research \
	  -H "Content-Type: application/json" \
	  -d '{"question": "What is the attention mechanism in transformers?", "context": {"domain": "ML"}}'

# View API docs
docs:
	@echo "API Docs: http://localhost:8000/docs"
	@echo "ReDoc: http://localhost:8000/redoc"