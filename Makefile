.PHONY: up down ingest ingest-migrate reset-index smoke ask test logs prod-build prod-up langfuse

up:
	docker compose up -d --build api qdrant prometheus grafana otel-collector

down:
	docker compose down

ingest:
	docker compose run --rm ingest python ingest.py --input /work/data/raw --collection docs

ingest-migrate:
	docker compose run --rm ingest python ingest.py --input /work/data/raw --collection docs --migrate-legacy

reset-index:
	docker compose run --rm ingest python ingest.py --input /work/data/raw --collection docs --reset

smoke:
	curl -fsS http://localhost:8000/health
	curl -fsS http://localhost:8000/tool.invoke -H "Content-Type: application/json" -d @ci/payloads/query_doc.json | jq '.result.output.items | length, .[0]'

ask:
	curl -fsS http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"¿Qué funcionalidades incluye este proyecto RAG MCP?","k":5}' | jq

test:
	docker compose run --rm api pytest -q /work/tests

logs:
	docker compose logs -f api ingest qdrant

langfuse:
	docker compose --profile langfuse up -d langfuse langfuse-db

prod-build:
	docker compose -f docker-compose.prod.yml build

prod-up:
	docker compose -f docker-compose.prod.yml up -d
