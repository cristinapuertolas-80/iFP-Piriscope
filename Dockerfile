# Imagen única de Piriscope: pipeline y dashboard (los servicios están en docker-compose.yml).
# Las mismas versiones que en CI y en la entrega: Python 3.12 + environment/requirements-lock.txt.
FROM python:3.12-slim

# HOME y la caché de Hugging Face en rutas escribibles por cualquier usuario: el contenedor no se ejecuta como root
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    HF_HOME=/app/data/.cache/huggingface

WORKDIR /app

# Antes que el código: las librerías solo se reinstalan si cambia el lockfile
COPY environment/requirements-lock.txt environment/
RUN pip install -r environment/requirements-lock.txt

COPY . .

USER 1000:1000
EXPOSE 8501

CMD ["streamlit", "run", "src/dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
