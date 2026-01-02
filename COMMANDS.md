# Comandos Útiles - Object Tracking System

## Setup Inicial

```bash
# Crear entorno virtual
python -m venv venv

# Activar (Windows)
.\venv\Scripts\activate

# Activar (Linux/Mac)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

## Ejecución Local

### API REST

```bash
# Método 1: Uvicorn directo
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Método 2: Script
python run_api.py

# Documentación
# http://localhost:8000/docs
# http://localhost:8000/redoc
```

### Streamlit App

```bash
# Iniciar Streamlit
streamlit run app/streamlit_app.py

# Abre automáticamente: http://localhost:8501
```

### Scripts de Prueba

```bash
# Probar tracker con video local
python test_tracking.py

# Probar API (requiere servidor corriendo)
python test_api.py
```

## Docker

### Build y Run

```bash
# Build imagen
docker build -t object-tracking:latest .

# Run solo API
docker run -p 8000:8000 object-tracking:latest

# Run con docker-compose (API + Streamlit)
docker-compose up -d

# Ver logs
docker-compose logs -f

# Detener servicios
docker-compose down

# Rebuild y restart
docker-compose up -d --build
```

### Comandos de Debug

```bash
# Entrar al contenedor
docker exec -it tracking-api bash

# Ver logs de un servicio específico
docker-compose logs -f api
docker-compose logs -f streamlit

# Reiniciar un servicio
docker-compose restart api
```

## Testing (Preparación para Proyecto 2)

```bash
# Instalar dependencias de testing
pip install pytest pytest-cov

# Correr tests
pytest tests/

# Con coverage
pytest --cov=src tests/

# Generar reporte HTML
pytest --cov=src --cov-report=html tests/
```

## Limpieza

```bash
# Limpiar archivos Python compilados
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f -name "*.pyc" -delete

# Windows PowerShell
Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem -Recurse -File -Filter "*.pyc" | Remove-Item -Force

# Limpiar outputs
rm -rf data/outputs/*
rm -rf data/uploads/*

# Limpiar Docker
docker-compose down -v  # También elimina volúmenes
docker system prune -a  # Limpieza profunda
```

## Git

```bash
# Inicializar repositorio
git init
git add .
git commit -m "Initial commit: Object Tracking System"

# Conectar a GitHub
git remote add origin https://github.com/tu-usuario/object-tracking-system.git
git branch -M main
git push -u origin main

# Crear .gitignore ya está incluido en el proyecto
```

## Producción (Ejemplo)

```bash
# Variables de entorno
export TRACKING_API_PORT=8000
export TRACKING_STREAMLIT_PORT=8501

# Correr en producción (sin reload)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

# Con Gunicorn + Uvicorn
gunicorn api.main:app --workers 4 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## Actualizar Dependencias

```bash
# Ver dependencias desactualizadas
pip list --outdated

# Actualizar todas
pip install --upgrade -r requirements.txt

# Congelar nuevas versiones
pip freeze > requirements.txt
```

## Descargar Modelos Manualmente

```bash
# Los modelos se descargan automáticamente, pero si quieres pre-descargarlos:
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
```

## Debugging

```bash
# Ejecutar con logs verbose
python -m uvicorn api.main:app --reload --log-level debug

# Ver uso de GPU
nvidia-smi

# Monitorear en tiempo real
watch -n 1 nvidia-smi  # Linux/Mac
```