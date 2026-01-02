"""
Video Processor: Combina detector + tracker para procesar videos
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
from collections import defaultdict

from .detector import ObjectDetector
from .tracker import ByteTracker


class VideoProcessor:
    """Procesa videos aplicando detección y tracking de objetos."""
    
    def __init__(
        self,
        detector: ObjectDetector,
        tracker: ByteTracker,
        classes_to_track: Optional[List[int]] = None
    ):
        """
        Args:
            detector: Instancia de ObjectDetector
            tracker: Instancia de ByteTracker
            classes_to_track: IDs de clases a trackear (None = todas)
                            Ej: [0] para solo personas
        """
        self.detector = detector
        self.tracker = tracker
        self.classes_to_track = classes_to_track
        
        # Estadísticas
        self.stats = defaultdict(int)
        self.track_durations = defaultdict(int)  # ID -> frames
        
    def process_video(
        self,
        input_path: str,
        output_path: str,
        show_progress: bool = True,
        draw_trails: bool = False,
        trail_length: int = 30
    ) -> Dict:
        """
        Procesa un video completo.
        
        Args:
            input_path: Ruta al video de entrada
            output_path: Ruta donde guardar el video procesado
            show_progress: Mostrar barra de progreso
            draw_trails: Dibujar estela del movimiento
            trail_length: Longitud de la estela (frames)
            
        Returns:
            Diccionario con estadísticas del procesamiento
        """
        # Abrir video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {input_path}")
        
        # Propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Configurar writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Reset tracker
        self.tracker.reset()
        self.stats.clear()
        self.track_durations.clear()
        
        print(f"\n📹 Procesando video: {Path(input_path).name}")
        print(f"   Dimensiones: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Frames totales: {total_frames}")
        print(f"   Clases a trackear: {self.classes_to_track or 'Todas'}\n")
        
        # Procesar frames
        frame_number = 0
        progress_bar = tqdm(total=total_frames, desc="Procesando", disable=not show_progress)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_number += 1
            
            # Detectar objetos
            detections = self.detector.detect(frame, classes=self.classes_to_track)
            
            # Actualizar tracker
            tracked_objects = self.tracker.update(detections)
            
            # Actualizar estadísticas
            self.stats['total_frames'] += 1
            self.stats['total_detections'] += len(detections)
            
            for obj in tracked_objects:
                self.track_durations[obj['track_id']] += 1
            
            # Dibujar en el frame
            frame_drawn = self._draw_tracks(
                frame, 
                tracked_objects,
                draw_trails=draw_trails,
                trail_length=trail_length
            )
            
            # Agregar info del frame
            frame_drawn = self._add_frame_info(frame_drawn, frame_number, tracked_objects)
            
            # Escribir frame
            out.write(frame_drawn)
            
            progress_bar.update(1)
        
        # Limpiar
        cap.release()
        out.release()
        progress_bar.close()
        
        # Calcular estadísticas finales
        final_stats = self._calculate_final_statistics()
        
        print(f"\nVideo procesado guardado en: {output_path}")
        print(f"\nEstadísticas:")
        print(f"   Objetos únicos trackeados: {final_stats['unique_objects']}")
        print(f"   Detecciones totales: {final_stats['total_detections']}")
        print(f"   Frames procesados: {final_stats['total_frames']}")
        print(f"   Duración promedio de track: {final_stats['avg_track_duration']:.1f} frames")
        
        return final_stats
    
    def _draw_tracks(
        self,
        frame: np.ndarray,
        tracked_objects: List[Dict],
        draw_trails: bool = False,
        trail_length: int = 30
    ) -> np.ndarray:
        """Dibuja los objetos trackeados en el frame."""
        frame_drawn = frame.copy()
        
        for obj in tracked_objects:
            track_id = obj['track_id']
            bbox = obj['bbox']
            class_name = obj['class_name']
            
            x1, y1, x2, y2 = bbox
            
            # Color único por track_id
            color = self._get_color_for_id(track_id)
            
            # Bounding box
            cv2.rectangle(frame_drawn, (x1, y1), (x2, y2), color, 2)
            
            # Label con ID
            label = f"ID:{track_id} {class_name}"
            
            # Fondo del label
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame_drawn,
                (x1, y1 - label_height - 10),
                (x1 + label_width, y1),
                color,
                -1
            )
            
            # Texto
            cv2.putText(
                frame_drawn,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # Dibujar estela si está habilitado
            if draw_trails and track_id in self.tracker.track_history:
                history = self.tracker.track_history[track_id]
                if len(history) > 1:
                    # Tomar solo los últimos N puntos
                    recent_history = history[-trail_length:]
                    
                    # Dibujar línea del trail
                    points = []
                    for hist_bbox in recent_history:
                        cx = int((hist_bbox[0] + hist_bbox[2]) / 2)
                        cy = int((hist_bbox[1] + hist_bbox[3]) / 2)
                        points.append((cx, cy))
                    
                    # Dibujar línea con transparencia
                    for i in range(len(points) - 1):
                        alpha = (i + 1) / len(points)  # Más opaco cerca del objeto
                        thickness = max(1, int(3 * alpha))
                        cv2.line(frame_drawn, points[i], points[i + 1], color, thickness)
        
        return frame_drawn
    
    def _add_frame_info(
        self,
        frame: np.ndarray,
        frame_number: int,
        tracked_objects: List[Dict]
    ) -> np.ndarray:
        """Agrega información del frame en la esquina."""
        frame_copy = frame.copy()
        
        # Info básica
        info_text = [
            f"Frame: {frame_number}",
            f"Objects: {len(tracked_objects)}",
            f"Total Tracked: {len(self.track_durations)}"
        ]
        
        # Contar por clase
        class_counts = defaultdict(int)
        for obj in tracked_objects:
            class_counts[obj['class_name']] += 1
        
        for class_name, count in class_counts.items():
            info_text.append(f"{class_name}: {count}")
        
        # Dibujar fondo semi-transparente
        overlay = frame_copy.copy()
        cv2.rectangle(overlay, (10, 10), (300, 30 + len(info_text) * 25), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame_copy, 0.4, 0, frame_copy)
        
        # Dibujar texto
        y_offset = 30
        for text in info_text:
            cv2.putText(
                frame_copy,
                text,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            y_offset += 25
        
        return frame_copy
    
    def _get_color_for_id(self, track_id: int) -> tuple:
        """Genera color consistente para cada track_id."""
        np.random.seed(track_id)
        return tuple(np.random.randint(100, 255, 3).tolist())
    
    def _calculate_final_statistics(self) -> Dict:
        """Calcula estadísticas finales del procesamiento."""
        tracker_stats = self.tracker.get_statistics()
        
        avg_duration = (
            np.mean(list(self.track_durations.values()))
            if self.track_durations else 0
        )
        
        return {
            'unique_objects': tracker_stats['total_tracks_created'],
            'total_detections': self.stats['total_detections'],
            'total_frames': self.stats['total_frames'],
            'avg_track_duration': avg_duration,
            'track_durations': dict(self.track_durations)
        }


# ==================== FUNCIÓN DE PRUEBA ====================

def test_video_processor():
    """Prueba el procesador de video con un video de ejemplo."""
    import urllib.request
    
    print("\n" + "="*60)
    print("🧪 PRUEBA DEL VIDEO PROCESSOR")
    print("="*60 + "\n")
    
    # Descargar video de prueba (pequeño)
    video_url = "https://www.sample-videos.com/video321/mp4/720/big_buck_bunny_720p_1mb.mp4"
    video_path = "test_video.mp4"
    output_path = "test_video_tracked.mp4"
    
    print("Descargando video de prueba (puede tardar un momento)...")
    try:
        urllib.request.urlretrieve(video_url, video_path)
        print("Video descargado")
    except Exception as e:
        print(f"Error descargando video: {e}")
        print("Usa tu propio video: colócalo como 'test_video.mp4'")
        return
    
    # Crear detector y tracker
    print("\n🔧 Inicializando detector y tracker...")
    detector = ObjectDetector(model_name="yolov8n.pt", conf_threshold=0.3)
    tracker = ByteTracker(track_threshold=0.3, match_threshold=0.5, max_age=30)
    
    # Crear procesador
    processor = VideoProcessor(
        detector=detector,
        tracker=tracker,
        classes_to_track=None  # Todas las clases
    )
    
    # Procesar video
    print("\nProcesando video...")
    stats = processor.process_video(
        input_path=video_path,
        output_path=output_path,
        show_progress=True,
        draw_trails=True,
        trail_length=20
    )
    
    print("\n" + "="*60)
    print("PRUEBA COMPLETADA!")
    print(f"Video con tracking guardado en: {output_path}")
    print("="*60 + "\n")
    
    # Limpiar
    Path(video_path).unlink(missing_ok=True)


if __name__ == "__main__":
    test_video_processor()