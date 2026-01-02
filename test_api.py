"""
Cliente de prueba para la API de Object Tracking
"""

import requests
import time
from pathlib import Path

# Configuración
API_URL = "http://localhost:8000"
VIDEO_PATH = "test_video.mp4"  # Cambia esto por tu video

print("="*60)
print("CLIENTE DE PRUEBA - OBJECT TRACKING API")
print("="*60)

# 1. Health Check
print("\n1. Verificando estado del servidor...")
response = requests.get(f"{API_URL}/health")
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")

# 2. Listar modelos disponibles
print("\n2. Consultando modelos disponibles...")
response = requests.get(f"{API_URL}/models")
models = response.json()
print(f"Modelos disponibles: {len(models['models'])}")
for model in models['models']:
    print(f"   - {model['name']}: {model['description']}")

# 3. Procesar video
print(f"\n3. Procesando video: {VIDEO_PATH}")

if not Path(VIDEO_PATH).exists():
    print(f"ERROR: No se encuentra el archivo {VIDEO_PATH}")
    print("Coloca un video llamado 'test_video.mp4' en la carpeta del proyecto")
    exit(1)

# Preparar el request
files = {
    'file': ('test_video.mp4', open(VIDEO_PATH, 'rb'), 'video/mp4')
}

data = {
    'draw_trails': True,
    'trail_length': 30,
    'conf_threshold': 0.5,
    'model_size': 'n',
    'classes_to_track': None  # Todas las clases
}

print("Parámetros:")
for key, value in data.items():
    print(f"   {key}: {value}")

print("\nEnviando video al servidor...")
start_time = time.time()

response = requests.post(
    f"{API_URL}/process-video",
    files=files,
    data=data
)

elapsed_time = time.time() - start_time

if response.status_code == 200:
    result = response.json()
    print("\nProcesamiento exitoso!")
    print(f"Tiempo total: {elapsed_time:.2f} segundos")
    print(f"Tiempo de procesamiento: {result['processing_time_seconds']:.2f} segundos")
    print(f"Archivo de salida: {result['output_filename']}")
    
    print("\nEstadísticas:")
    stats = result['statistics']
    print(f"   Objetos únicos: {stats['unique_objects']}")
    print(f"   Total detecciones: {stats['total_detections']}")
    print(f"   Frames procesados: {stats['total_frames']}")
    print(f"   Duración promedio: {stats['avg_track_duration']:.1f} frames")
    
    # 4. Descargar video procesado
    print(f"\n4. Descargando video procesado...")
    output_filename = result['output_filename']
    
    download_response = requests.get(
        f"{API_URL}/download/{output_filename}",
        stream=True
    )
    
    if download_response.status_code == 200:
        output_path = f"api_output_{output_filename}"
        with open(output_path, 'wb') as f:
            for chunk in download_response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"Video descargado: {output_path}")
        
        # 5. Limpiar archivo del servidor (opcional)
        print(f"\n5. ¿Limpiar archivo del servidor? (s/n)")
        clean = input().lower().strip()
        
        if clean == 's':
            delete_response = requests.delete(f"{API_URL}/cleanup/{output_filename}")
            if delete_response.status_code == 200:
                print("Archivo eliminado del servidor")
            else:
                print("Error al eliminar archivo")
    else:
        print(f"Error descargando video: {download_response.status_code}")
else:
    print(f"\nError: {response.status_code}")
    print(response.json())

print("\n" + "="*60)
print("PRUEBA COMPLETADA")
print("="*60)