FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /work/app
RUN apt-get update && apt-get install -y --no-install-recommends curl tesseract-ocr poppler-utils && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt
COPY . .
# Usuario sin privilegios (uid 1000, el habitual del host con el bind mount
# .:/work). Con home propia: sentence-transformers descarga los modelos a
# ~/.cache/huggingface.
RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8000
