.PHONY: help setup test lint backtest up down ci clean

help:
	@echo "PumpGuard - Command Line Tasks"
	@echo "  make setup     - Install dependencies"
	@echo "  make test      - Run test suite with pytest"
	@echo "  make lint      - Run ruff linter and type checks"
	@echo "  make backtest  - Run retrospective backtest runner"
	@echo "  make up        - Start local containers with docker-compose"
	@echo "  make down      - Stop docker-compose containers"
	@echo "  make ci        - Run linting and test suite for CI validation"

setup:
	pip install -r requirements-dev.txt

test:
	pytest tests/ -v --cov=app --cov-report=term-missing

lint:
	ruff check app tests dashboard
	mypy app

backtest:
	python -m app.evaluation.runner

up:
	docker compose up -d

down:
	docker compose down

ci: lint test

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov __pycache__
