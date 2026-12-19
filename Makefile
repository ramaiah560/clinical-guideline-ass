.PHONY: install test evals compare run a2a docker lint
export LLM_MODE ?= offline

install:
	pip install -r requirements.txt

test:
	pytest

evals:
	python evals/run_evals.py

compare:
	python evals/compare_models.py

run:
	uvicorn clinical_agent.api:app --reload --port 8003

a2a:
	uvicorn clinical_agent.a2a_server:app --reload --port 9003

docker:
	docker compose up --build

lint:
	ruff check .
