import os

# setup_otel() se ejecuta al importar main: sin esto cada sesión de tests
# intentaba exportar trazas a otel-collector:4317 y ensuciaba la salida.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
