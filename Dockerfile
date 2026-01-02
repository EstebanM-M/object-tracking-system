# Usar imagen base de Python
FROM python:3.10-slim

# Información del mantenedor
LABEL maintainer="esteban@example.com"
LABEL description="Object Tracking System - API y Streamlit App"

# Variables de entorno
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Crear directorio de trabajo
WORKDIR /app

# Copiar archivos de dependencias
COPY requirements.txt .

# Instalar dependencias de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código fuente
COPY src/ ./src/
COPY api/ ./api/
COPY app/ ./app/

# Crear directorios necesarios
RUN mkdir -p data/uploads data/outputs models

# Exponer puertos
EXPOSE 8000 8501

# Comando por defecto (API)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]