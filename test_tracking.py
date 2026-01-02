"""
Script simple para probar el sistema de tracking
Asegúrate de tener un video llamado 'test_video.mp4' en la carpeta del proyecto
"""

from src.detector import ObjectDetector
from src.tracker import ByteTracker
from src.video_processor import VideoProcessor

# Configuración
INPUT_VIDEO = "test_video.mp4"  # Cambia esto si tu video tiene otro nombre
OUTPUT_VIDEO = "output_tracked.mp4"

# Clases a trackear (opcional)
# None = todas las clases
# [0] = solo personas
# [0, 2, 3] = personas, autos, motos
CLASSES_TO_TRACK = None  # Cambia a [0] si solo quieres trackear personas

print("\n" + "="*60)
print("OBJECT TRACKING SYSTEM - PRUEBA")
print("="*60 + "\n")

# Crear componentes
print("Inicializando detector...")
detector = ObjectDetector(
    model_name="yolov8n.pt",  # Cambia a yolov8s.pt para mejor precisión
    conf_threshold=0.3
)

print("Inicializando tracker...")
tracker = ByteTracker(
    track_threshold=0.3,
    match_threshold=0.5,
    max_age=30
)

print("Creando procesador de video...")
processor = VideoProcessor(
    detector=detector,
    tracker=tracker,
    classes_to_track=CLASSES_TO_TRACK
)

# Procesar video
print("\nIniciando procesamiento...\n")
stats = processor.process_video(
    input_path=INPUT_VIDEO,
    output_path=OUTPUT_VIDEO,
    show_progress=True,
    draw_trails=True,  # Cambia a False si no quieres estelas
    trail_length=30
)

print("\n" + "="*60)
print("¡PROCESAMIENTO COMPLETADO!")
print("="*60)
print(f"\nVideo guardado en: {OUTPUT_VIDEO}")
print(f"\nResumen:")
print(f"   - Objetos únicos: {stats['unique_objects']}")
print(f"   - Total detecciones: {stats['total_detections']}")
print(f"   - Frames procesados: {stats['total_frames']}")
print(f"   - Duración promedio: {stats['avg_track_duration']:.1f} frames")

# Detalles por objeto (top 10)
print(f"\nTop 10 objetos con mayor duración:")
sorted_tracks = sorted(
    stats['track_durations'].items(),
    key=lambda x: x[1],
    reverse=True
)[:10]

for track_id, duration in sorted_tracks:
    print(f"   ID {track_id}: {duration} frames")

print("\nTip: Abre el video '{OUTPUT_VIDEO}' para ver los resultados!")
print("="*60 + "\n")