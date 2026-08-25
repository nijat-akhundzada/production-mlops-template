.PHONY: setup lint format test services-up services-down train

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

services-up:
	docker compose up -d --build

services-down:
	docker compose down

train:
	uv run ml-template train

