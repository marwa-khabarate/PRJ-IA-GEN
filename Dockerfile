FROM python:3.12.10-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends tesseract-ocr libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
COPY requirements-pgvector.txt .
RUN python -m pip install -r requirements.txt -r requirements-pgvector.txt
COPY *.py ./
COPY prompts ./prompts
COPY .streamlit ./.streamlit
RUN groupadd --gid 10001 maintidoc && useradd --uid 10001 --gid 10001 --create-home maintidoc \
    && mkdir -p /app/artifacts && chown maintidoc:maintidoc /app/artifacts
USER maintidoc
