# RAG MCP Demo: agente sobre documentos con vector DB local

Proyecto completo para ejecutar en WSL2 + Docker un agente RAG que usa una tool estilo MCP (`doc_search`) para buscar evidencias en documentos y responder con citas.

## Qué incluye

- FastAPI con `/health`, `/tool.invoke`, `/ask` y `/metrics`.
- Tool MCP `doc_search` con manifest JSON.
- Qdrant como vector DB local.
- Ingesta de PDF, Markdown, HTML y TXT.
- OCR opcional para PDFs escaneados.
- Embeddings `sentence-transformers/all-MiniLM-L6-v2`.
- Re-ranking opcional con `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Respuestas con `source`, `page` y `chunk_id`.
- Prometheus, OpenTelemetry Collector y Grafana.
- Perfil opcional Langfuse.
- Smoke test, test básico y Compose de producción con Nginx.

## Arquitectura

```text
Usuario -> FastAPI /ask -> Agente -> tool.invoke/doc_search -> Qdrant
                                      ^                    |
                                      |                    v
                                  embeddings       chunks + payload
```

La tool devuelve fragmentos relevantes. El agente no inventa contenido: si no hay evidencia, responde que no hay suficiente contexto.

## Puesta en marcha local

Requisitos: Docker Desktop con integración WSL2, Ubuntu WSL2, `make`, `curl` y `jq`.

```bash
cp .env.example .env
make up
make ingest
make smoke
make ask
```

Servicios:

- API: http://localhost:8000/docs
- Qdrant: http://localhost:6333/dashboard
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 `admin/admin` (cambia la contraseña con `GRAFANA_ADMIN_PASSWORD` en `.env`)

## Añadir documentos

Copia documentos en `data/raw/`:

```bash
cp ~/Downloads/*.pdf data/raw/
make ingest
```

Reingestar es seguro: cada fichero se sustituye como una generación nueva que solo
se hace visible al confirmarse, y las anteriores se retiran después.

Un fichero que no se puede leer (PDF corrupto o con contraseña de apertura) se
omite con un aviso y conserva lo que ya tuviera indexado; el resto se ingiere y
`make ingest` termina con código 1 listando los ficheros ilegibles (sin aplicar
`--migrate-legacy`, que solo es seguro tras una ingesta sin errores).

**Tras actualizar desde una versión anterior** (ids basados en `path.name`), la
primera ingesta debe purgar esos puntos antiguos con la raíz de entrada original
completa; la purga es opcional porque se infiere de la entrada y sería ambigua con
entradas parciales:

```bash
make ingest-migrate   # = ingest.py ... --migrate-legacy  (o MIGRATE_LEGACY=1)
```

Alternativa sin ambigüedad: recrear el índice desde cero.

```bash
make reset-index      # = ingest.py ... --reset
```

Limitación conocida: cada ingesta, al confirmar, solo borra la generación que
estaba activa cuando empezó (y los puntos anteriores al esquema); es la única
regla segura sin relojes ni operaciones atómicas de comparación. Por eso quedan
como restos en Qdrant, nunca visibles en las búsquedas, los puntos de una ingesta
que muere a mitad (proceso matado, contenedor caído), los de una confirmación que
no se pudo verificar y las generaciones sustituidas por ingestas concurrentes que
no las llegaron a ver. Lo mismo pasa con los marcadores *pendientes* de
`<colección>_sources` que una ingesta interrumpida o una limpieza fallida no
llegó a retirar: ninguna ingesta posterior los completa ni los purga (son
inofensivos para los resultados: la búsqueda los excluye, con un tope de 1000 en
su modo de respaldo).
Todos estos restos ocupan espacio hasta que se recrea el índice con
`make reset-index`, la única vía de purga.

OCR para PDFs escaneados:

```bash
docker compose run --rm ingest python ingest.py --input /work/data/raw --collection docs --ocr
```

## Uso de la tool MCP

```bash
curl -s http://localhost:8000/tool.invoke \
  -H "Content-Type: application/json" \
  -d '{"tool":"doc_search","input":{"query":"¿Qué incluye el proyecto?","k":5}}' | jq
```

Filtro por fichero (`source`, opcional): es la ruta del fichero **relativa a
`data/raw`**, con `/` como separador (también en subcarpetas), y la coincidencia
es **exacta**: sin prefijos, carpetas ni comodines. Es el mismo valor que devuelve
cada resultado en `source`, así que se puede copiar de una respuesta anterior;
`chunk_id` sigue el formato `<source>:<página>:<n>`.

```bash
curl -s http://localhost:8000/tool.invoke \
  -H "Content-Type: application/json" \
  -d '{"tool":"doc_search","input":{"query":"límites de tamaño","k":3,"source":"manuales/2024/guia.pdf"}}' | jq
```

Los índices creados con versiones anteriores guardaban solo el nombre del fichero
(`guia.pdf`); para que el filtro y las citas usen rutas hay que reingerir
(`make ingest-migrate` o `make reset-index`, ver [Añadir documentos](#añadir-documentos)).

Contrato de salida:

```json
{
  "result": {
    "output": {
      "items": [
        {
          "text": "fragmento",
          "score": 0.82,
          "source": "manuales/2024/guia.pdf",
          "cursor": {"page": 3, "chunk_id": "manuales/2024/guia.pdf:3:0"}
        }
      ]
    }
  }
}
```

## Uso del agente

```bash
curl -s http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"¿Qué funcionalidades incluye este proyecto RAG MCP?","k":5}' | jq
```

## Observabilidad

Prometheus scrapea `/metrics`. Grafana carga automáticamente el dashboard `RAG MCP` con requests y latencia p95 de búsqueda.

OpenTelemetry exporta trazas al collector. Por defecto se imprimen con exporter `debug`. Para producción puedes sustituirlo por Tempo, Jaeger u otro backend OTLP.

Langfuse está preparado como perfil opcional:

```bash
make langfuse
```

Luego configura en `.env`:

```env
ENABLE_LANGFUSE=true
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=http://langfuse:3000
```

## Tests y evaluación

```bash
make test
python scripts/eval_smoke.py
```

Criterio mínimo del smoke test: `items.length >= 1` y al menos un resultado con `source` o `cursor`.

## Despliegue a producción

Servidor recomendado barato: VPS Ubuntu 24.04 con 2-4 vCPU, 8-16 GB RAM y 80+ GB SSD. Para RAG CPU local pequeño, 8 GB funciona; para muchos documentos o re-ranking intensivo, mejor 16 GB.

Pasos:

```bash
git clone <tu-repo>
cd rag-mcp-demo
cp .env.example .env
# Ajusta .env: dominio, claves, colección, Langfuse, etc.
docker compose -f docker-compose.prod.yml up -d --build
```

Con dominio real añade TLS con Caddy, Traefik o certbot. Este repo deja Nginx HTTP mínimo para simplificar. Recomendaciones obligatorias en producción:

- No expongas Qdrant públicamente.
- Protege `/tool.invoke` y `/ask` con API key o autenticación OAuth2.
- Persistencia y backups del volumen `qdrant_data`.
- Límites de tamaño de documentos.
- Logs centralizados.
- Variables secretas fuera de Git.

## Personalización

Cambiar embeddings:

```env
EMBEDDING_MODEL=intfloat/multilingual-e5-small
```

Desactivar re-ranker:

```env
ENABLE_RERANKER=false
```

Cambiar colección:

```env
QDRANT_COLLECTION=boe_docs
```

## Notas de diseño

El agente usa una estrategia extractiva por defecto porque es reproducible y reduce alucinaciones. Está preparado para conectar un LLM de Hugging Face, pero el modo base ya resuelve el objetivo principal: recuperación semántica, trazabilidad y citas.

## Licencia

[MIT](LICENSE).
