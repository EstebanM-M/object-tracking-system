# Object Tracking System

Sistema end-to-end de detección y seguimiento de objetos en videos usando YOLOv8 y ByteTrack.

## Características

- **Detección de objetos**: YOLOv8 pre-entrenado en COCO (80 clases)
- **Tracking multi-objeto**: Algoritmo ByteTrack con Kalman Filter
- **API REST**: FastAPI para procesamiento programático
- **Interfaz visual**: Streamlit app para uso interactivo
- **Dockerizado**: Despliegue fácil con Docker Compose
- **Métricas completas**: Estadísticas de tracking y duración

## Demo

![Demo](docs/demo.gif)

## Casos de Uso

- **Retail**: Conteo de personas, análisis de flujo de clientes
- **Seguridad**: Vigilancia, detección de intrusos, monitoreo perimetral
- **Tráfico**: Monitoreo vehicular, detección de congestión
- **Logística**: Tracking de paquetes en líneas de producción

## Requisitos

- Python 3.9+
- OpenCV
- PyTorch
- (Opcional) GPU con CUDA para procesamiento más rápido

## Instalación

### Opción 1: Local

```bash
# Clonar repositorio
git clone https://github.com/EstebanM-M/object-tracking-system.git
cd object-tracking-system

# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### Opción 2: Docker (Recomendado)

```bash
# Clonar repositorio
git clone https://github.com/EstebanM-M/object-tracking-system.git
cd object-tracking-system

# Iniciar servicios
docker-compose up -d

# La API estará en: http://localhost:8000
# Streamlit estará en: http://localhost:8501
```

## Uso

### 1. Streamlit App (Interfaz Visual)

```bash
streamlit run app/streamlit_app.py
```

Abre tu navegador en `http://localhost:8501` y:
1. Configura parámetros en el sidebar
2. Sube tu video
3. Haz clic en "Procesar Video"
4. Descarga el resultado

### 2. API REST

#### Iniciar servidor

```bash
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Documentación interactiva: `http://localhost:8000/docs`

#### Endpoints principales

**GET /health** - Health check
```bash
curl http://localhost:8000/health
```

**POST /process-video** - Procesar video
```bash
curl -X POST "http://localhost:8000/process-video" \
  -F "file=@video.mp4" \
  -F "conf_threshold=0.5" \
  -F "model_size=n" \
  -F "draw_trails=true"
```

**GET /download/{filename}** - Descargar video procesado
```bash
curl -O http://localhost:8000/download/output_123.mp4
```

### 3. Script Python

```python
from src.detector import ObjectDetector
from src.tracker import ByteTracker
from src.video_processor import VideoProcessor

# Crear detector y tracker
detector = ObjectDetector(model_name="yolov8n.pt", conf_threshold=0.5)
tracker = ByteTracker(track_threshold=0.5, match_threshold=0.5, max_age=30)

# Crear procesador
processor = VideoProcessor(
    detector=detector,
    tracker=tracker,
    classes_to_track=None  # None = todas las clases
)

# Procesar video
stats = processor.process_video(
    input_path="input.mp4",
    output_path="output.mp4",
    draw_trails=True,
    trail_length=30
)

print(f"Objetos únicos: {stats['unique_objects']}")
print(f"Total detecciones: {stats['total_detections']}")
```

## Configuración

### Modelos disponibles

| Modelo | Tamaño | Velocidad | Precisión (mAP) |
|--------|--------|-----------|-----------------|
| yolov8n | 6 MB | Muy rápido | ~37% |
| yolov8s | 22 MB | Rápido | ~44% |
| yolov8m | 52 MB | Medio | ~50% |
| yolov8l | 87 MB | Lento | ~53% |
| yolov8x | 136 MB | Muy lento | ~54% |

### Parámetros de tracking

- `conf_threshold`: Confianza mínima para detecciones (0.0 - 1.0)
- `track_threshold`: Confianza mínima para crear nuevo track
- `match_threshold`: IoU mínimo para asociar detección con track
- `max_age`: Frames máximos sin detección antes de eliminar track

### Clases COCO (principales)

```
0: person       2: car          5: bus          16: dog
1: bicycle      3: motorcycle   7: truck        17: horse
```

[Ver lista completa](https://cocodataset.org/#explore)

## Arquitectura

```
object-tracking-system/
├── src/
│   ├── detector.py         # YOLOv8 wrapper
│   ├── tracker.py          # ByteTrack implementation
│   └── video_processor.py  # Pipeline completo
├── api/
│   ├── main.py            # FastAPI app
│   └── schemas.py         # Pydantic models
├── app/
│   └── streamlit_app.py   # Streamlit demo
├── data/
│   ├── uploads/           # Videos de entrada
│   └── outputs/           # Videos procesados
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Stack Tecnológico

- **Deep Learning**: YOLOv8 (Ultralytics), PyTorch
- **Computer Vision**: OpenCV, NumPy
- **Tracking**: ByteTrack, Kalman Filter (filterpy)
- **API**: FastAPI, Uvicorn, Pydantic
- **Frontend**: Streamlit
- **Deployment**: Docker, Docker Compose

## Limitaciones Conocidas

- Modelo pre-entrenado en COCO (80 clases generales)
- Puede confundir objetos visualmente similares
- Rendimiento depende de hardware (GPU recomendada)
- Videos de alta resolución requieren más tiempo de procesamiento

## Mejoras Futuras

- [ ] Fine-tuning para dominios específicos
- [ ] Soporte para real-time webcam
- [ ] Modelos especializados por caso de uso
- [ ] Métricas de evaluación (mAP, MOTA)
- [ ] Base de datos para logging de procesamiento
- [ ] Autenticación en la API
- [ ] Deploy en cloud (AWS, GCP, Azure)

## Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## Licencia

Este proyecto está bajo la Licencia MIT. Ver `LICENSE` para más detalles.

## Autor

**Esteban** - [LinkedIn](https://www.linkedin.com/in/esteban-morales-mahecha/) | [GitHub](https://github.com/EstebanM-M?tab=repositories)

## Reconocimientos

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)

## Contacto

Para preguntas o sugerencias, contacta a: Estebanmoralesm@outlook.com