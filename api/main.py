"""
FastAPI Application para Object Tracking System
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import torch
import time
import uuid
from pathlib import Path
import shutil
from typing import Optional

from src.detector import ObjectDetector
from src.tracker import ByteTracker
from src.video_processor import VideoProcessor
from api.schemas import (
    ProcessVideoResponse,
    HealthResponse,
    ErrorResponse
)

# Configuración
UPLOAD_DIR = Path("data/uploads")
OUTPUT_DIR = Path("data/outputs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Crear aplicación FastAPI
app = FastAPI(
    title="Object Tracking API",
    description="API REST para detección y tracking de objetos en videos",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS (para permitir requests desde frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache de modelos (para no recargarlos en cada request)
detector_cache = {}


def get_detector(model_size: str = "n", conf_threshold: float = 0.5) -> ObjectDetector:
    """Obtiene o crea un detector (con cache)."""
    cache_key = f"{model_size}_{conf_threshold}"
    
    if cache_key not in detector_cache:
        model_name = f"yolov8{model_size}.pt"
        detector_cache[cache_key] = ObjectDetector(
            model_name=model_name,
            conf_threshold=conf_threshold
        )
    
    return detector_cache[cache_key]


@app.get("/", response_model=HealthResponse)
async def root():
    """Endpoint raíz - Health check básico."""
    return {
        "status": "online",
        "version": "1.0.0",
        "gpu_available": torch.cuda.is_available()
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check detallado."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "gpu_available": torch.cuda.is_available()
    }


@app.post("/process-video", response_model=ProcessVideoResponse)
async def process_video(
    file: UploadFile = File(..., description="Video a procesar (MP4, AVI, MOV)"),
    draw_trails: bool = Form(False, description="Dibujar estelas de movimiento"),
    trail_length: int = Form(30, description="Longitud de estela (frames)"),
    conf_threshold: float = Form(0.5, description="Umbral de confianza (0-1)"),
    model_size: str = Form("n", description="Tamaño del modelo (n, s, m, l, x)"),
    classes_to_track: Optional[str] = Form(None, description="IDs de clases separados por coma (ej: 0,2,3)")
):
    """
    Procesa un video aplicando detección y tracking de objetos.
    
    Parámetros:
    - file: Video a procesar
    - draw_trails: Si dibujar estelas de movimiento
    - trail_length: Longitud de la estela en frames
    - conf_threshold: Umbral de confianza para detecciones
    - model_size: Tamaño del modelo YOLOv8 (n=nano, s=small, m=medium, l=large, x=xlarge)
    - classes_to_track: IDs de clases a trackear (None = todas)
    
    Retorna:
    - Información del procesamiento y ruta al video procesado
    """
    
    # Validar tipo de archivo
    allowed_extensions = [".mp4", ".avi", ".mov", ".mkv"]
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado. Use: {', '.join(allowed_extensions)}"
        )
    
    # Validar tamaño del modelo
    if model_size not in ["n", "s", "m", "l", "x"]:
        raise HTTPException(status_code=400, detail="model_size debe ser: n, s, m, l, o x")
    
    # Parsear classes_to_track
    classes_list = None
    if classes_to_track:
        try:
            classes_list = [int(c.strip()) for c in classes_to_track.split(",")]
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="classes_to_track debe ser una lista de números separados por coma"
            )
    
    # Generar nombres únicos
    unique_id = str(uuid.uuid4())[:8]
    input_filename = f"input_{unique_id}{file_ext}"
    output_filename = f"output_{unique_id}.mp4"
    
    input_path = UPLOAD_DIR / input_filename
    output_path = OUTPUT_DIR / output_filename
    
    try:
        # Guardar archivo subido
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Crear detector y tracker
        detector = get_detector(model_size=model_size, conf_threshold=conf_threshold)
        tracker = ByteTracker(
            track_threshold=conf_threshold,
            match_threshold=0.5,
            max_age=30
        )
        
        # Crear procesador
        processor = VideoProcessor(
            detector=detector,
            tracker=tracker,
            classes_to_track=classes_list
        )
        
        # Procesar video
        start_time = time.time()
        
        stats = processor.process_video(
            input_path=str(input_path),
            output_path=str(output_path),
            show_progress=False,  # No mostrar en API
            draw_trails=draw_trails,
            trail_length=trail_length
        )
        
        processing_time = time.time() - start_time
        
        # Limpiar archivo de entrada
        input_path.unlink()
        
        return ProcessVideoResponse(
            success=True,
            message="Video procesado exitosamente",
            output_filename=output_filename,
            statistics=stats,
            processing_time_seconds=round(processing_time, 2)
        )
    
    except Exception as e:
        # Limpiar archivos en caso de error
        if input_path.exists():
            input_path.unlink()
        if output_path.exists():
            output_path.unlink()
        
        raise HTTPException(
            status_code=500,
            detail=f"Error procesando video: {str(e)}"
        )


@app.get("/download/{filename}")
async def download_video(filename: str):
    """
    Descarga un video procesado.
    
    Parámetros:
    - filename: Nombre del archivo retornado por /process-video
    """
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
    
    return FileResponse(
        path=file_path,
        media_type="video/mp4",
        filename=filename
    )


@app.delete("/cleanup/{filename}")
async def cleanup_video(filename: str):
    """
    Elimina un video procesado del servidor.
    
    Parámetros:
    - filename: Nombre del archivo a eliminar
    """
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
    
    try:
        file_path.unlink()
        return {"success": True, "message": f"Archivo {filename} eliminado"}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error eliminando archivo: {str(e)}"
        )


@app.get("/models")
async def list_models():
    """Lista los modelos disponibles y sus características."""
    return {
        "models": [
            {
                "size": "n",
                "name": "yolov8n.pt",
                "description": "Nano - Más rápido, menor precisión",
                "file_size_mb": 6,
                "speed": "very_fast"
            },
            {
                "size": "s",
                "name": "yolov8s.pt",
                "description": "Small - Balance velocidad/precisión",
                "file_size_mb": 22,
                "speed": "fast"
            },
            {
                "size": "m",
                "name": "yolov8m.pt",
                "description": "Medium - Buena precisión",
                "file_size_mb": 52,
                "speed": "medium"
            },
            {
                "size": "l",
                "name": "yolov8l.pt",
                "description": "Large - Alta precisión",
                "file_size_mb": 87,
                "speed": "slow"
            },
            {
                "size": "x",
                "name": "yolov8x.pt",
                "description": "XLarge - Máxima precisión",
                "file_size_mb": 136,
                "speed": "very_slow"
            }
        ],
        "classes": {
            "0": "person",
            "1": "bicycle",
            "2": "car",
            "3": "motorcycle",
            "5": "bus",
            "7": "truck",
            "note": "Total 80 clases COCO - ver documentación completa"
        }
    }


if __name__ == "__main__":
    print("Iniciando Object Tracking API...")
    print("Documentación: http://localhost:8000/docs")
    print("GPU disponible:", torch.cuda.is_available())
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )