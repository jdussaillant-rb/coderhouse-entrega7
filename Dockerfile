FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY data ./data

# Sin root. El índice de Chroma es lo único que se escribe (volumen vectorstore).
RUN useradd --create-home --uid 1000 orquestador && mkdir vectorstore && chown orquestador vectorstore
USER orquestador

# La API por defecto; el worker usa la misma imagen con `python -m app.worker`.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
