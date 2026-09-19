# Documento de ejemplo RAG MCP

Este proyecto implementa un agente RAG local que consulta documentos mediante una tool compatible con el patrón Model Context Protocol. El objetivo principal es responder preguntas del usuario con fragmentos recuperados desde una base vectorial local.

La arquitectura incluye FastAPI, Qdrant, sentence-transformers, una herramienta doc_search, ingestión de documentos PDF, Markdown, HTML y texto plano, y respuestas con citas por fuente, página y chunk.

Las mejoras opcionales incluidas son re-ranking con CrossEncoder, OCR para PDFs escaneados, métricas Prometheus, trazas OpenTelemetry, dashboard Grafana, perfil opcional Langfuse y scripts de evaluación y smoke test.

En producción se recomienda desplegar detrás de Nginx o Traefik, persistir el volumen de Qdrant, proteger los endpoints con autenticación y configurar copias de seguridad periódicas.
