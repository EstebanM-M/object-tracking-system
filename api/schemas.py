"""
Schemas de Pydantic para validación de datos de la API
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict


class ProcessVideoRequest(BaseModel):
    """Request para procesar un video."""
    draw_trails: bool = Field(default=False, description="Dibujar estelas de movimiento")
    trail_length: int = Field(default=30, ge=1, le=100, description="Longitud de estela en frames")
    conf_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Umbral de confianza (0-1)")
    classes_to_track: Optional[List[int]] = Field(default=None, description="IDs de clases a trackear (None = todas)")
    model_size: str = Field(default="n", pattern="^(n|s|m|l|x)$", description="Tamaño del modelo: n, s, m, l, x")


class TrackStatistics(BaseModel):
    """Estadísticas de un track individual."""
    track_id: int
    duration_frames: int
    class_name: str


class ProcessVideoResponse(BaseModel):
    """Response después de procesar un video."""
    success: bool
    message: str
    output_filename: str
    statistics: Dict
    processing_time_seconds: float
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Video procesado exitosamente",
                "output_filename": "output_123456.mp4",
                "statistics": {
                    "unique_objects": 10,
                    "total_detections": 150,
                    "total_frames": 300,
                    "avg_track_duration": 30.5
                },
                "processing_time_seconds": 45.2
            }
        }


class HealthResponse(BaseModel):
    """Response del health check."""
    status: str
    version: str
    gpu_available: bool


class ErrorResponse(BaseModel):
    """Response de error."""
    success: bool = False
    error: str
    detail: Optional[str] = None