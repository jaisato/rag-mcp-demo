import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from settings import settings

REQUESTS = Counter("rag_mcp_requests_total", "Total API requests", ["endpoint"])
SEARCH_LATENCY = Histogram("rag_mcp_search_seconds", "Search latency seconds")


def build_span_exporter() -> OTLPSpanExporter | None:
    """Exportador OTLP según la configuración estándar de OpenTelemetry.

    No se fuerza ``insecure=True`` (antes sí): con un endpoint sin esquema
    (``collector.example.com:4317``) las trazas salían en claro aunque el
    exportador habría usado TLS. Decide el propio exportador por el esquema y por
    ``OTEL_EXPORTER_OTLP[_TRACES]_INSECURE``; ``http://`` sigue siendo en claro.
    ``OTEL_TRACES_EXPORTER=none`` no exporta: docker-compose.prod.yml no tiene
    collector y el BatchSpanProcessor llenaba el log de reintentos fallidos
    contra otel-collector:4317.
    """
    if os.getenv("OTEL_TRACES_EXPORTER", "").strip().lower() == "none":
        return None
    return OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)


def setup_otel(app):
    provider = TracerProvider(resource=Resource.create({"service.name": settings.otel_service_name}))
    exporter = build_span_exporter()
    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)

def metrics_response():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
