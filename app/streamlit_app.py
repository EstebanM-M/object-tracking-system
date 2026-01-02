"""
Streamlit Demo App para Object Tracking System
"""

import streamlit as st
import sys
from pathlib import Path
import tempfile
import time

# Agregar root al path (temporal, para que funcione con streamlit run)
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.detector import ObjectDetector
from src.tracker import ByteTracker
from src.video_processor import VideoProcessor

# Configuración de la página
st.set_page_config(
    page_title="Object Tracking System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("🎯 Object Tracking System")
st.markdown("### Detección y seguimiento de objetos en videos")

# Sidebar - Configuración
st.sidebar.header("⚙️ Configuración")

# Modelo
model_size = st.sidebar.selectbox(
    "Tamaño del modelo",
    options=["n", "s", "m", "l", "x"],
    index=0,
    help="n=rápido/menos preciso, x=lento/más preciso"
)

model_names = {
    "n": "YOLOv8 Nano (rápido)",
    "s": "YOLOv8 Small (balanceado)",
    "m": "YOLOv8 Medium (preciso)",
    "l": "YOLOv8 Large (muy preciso)",
    "x": "YOLOv8 XLarge (máxima precisión)"
}

st.sidebar.info(f"Modelo seleccionado: {model_names[model_size]}")

# Umbral de confianza
conf_threshold = st.sidebar.slider(
    "Umbral de confianza",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="Confianza mínima para considerar una detección"
)

# Opciones de visualización
draw_trails = st.sidebar.checkbox(
    "Dibujar estelas de movimiento",
    value=True,
    help="Mostrar el rastro del movimiento de los objetos"
)

if draw_trails:
    trail_length = st.sidebar.slider(
        "Longitud de estela (frames)",
        min_value=5,
        max_value=100,
        value=30,
        step=5
    )
else:
    trail_length = 30

# Clases a trackear
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Clases a detectar")

track_all = st.sidebar.checkbox("Todas las clases", value=True)

classes_to_track = None
if not track_all:
    common_classes = {
        "Persona": 0,
        "Bicicleta": 1,
        "Auto": 2,
        "Moto": 3,
        "Bus": 5,
        "Camión": 7
    }
    
    selected_classes = st.sidebar.multiselect(
        "Selecciona clases",
        options=list(common_classes.keys()),
        default=["Persona", "Auto"]
    )
    
    if selected_classes:
        classes_to_track = [common_classes[name] for name in selected_classes]

# Main content
st.markdown("---")

# Upload de video
uploaded_file = st.file_uploader(
    "📹 Sube un video para procesar",
    type=["mp4", "avi", "mov", "mkv"],
    help="Formatos soportados: MP4, AVI, MOV, MKV"
)

if uploaded_file is not None:
    # Mostrar información del archivo
    file_details = {
        "Nombre": uploaded_file.name,
        "Tamaño": f"{uploaded_file.size / 1_000_000:.2f} MB",
        "Tipo": uploaded_file.type
    }
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Nombre", file_details["Nombre"])
    with col2:
        st.metric("Tamaño", file_details["Tamaño"])
    with col3:
        st.metric("Tipo", file_details["Tipo"])
    
    st.markdown("---")
    
    # Botón de procesamiento
    if st.button("🚀 Procesar Video", type="primary", use_container_width=True):
        
        # Crear archivos temporales
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_input:
            tmp_input.write(uploaded_file.read())
            input_path = tmp_input.name
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_output:
            output_path = tmp_output.name
        
        try:
            # Progress bar y status
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # 1. Inicializar modelo
            status_text.text("🔧 Inicializando detector...")
            progress_bar.progress(10)
            
            detector = ObjectDetector(
                model_name=f"yolov8{model_size}.pt",
                conf_threshold=conf_threshold
            )
            
            # 2. Inicializar tracker
            status_text.text("🔧 Inicializando tracker...")
            progress_bar.progress(20)
            
            tracker = ByteTracker(
                track_threshold=conf_threshold,
                match_threshold=0.5,
                max_age=30
            )
            
            # 3. Crear procesador
            status_text.text("🔧 Creando procesador...")
            progress_bar.progress(30)
            
            processor = VideoProcessor(
                detector=detector,
                tracker=tracker,
                classes_to_track=classes_to_track
            )
            
            # 4. Procesar video
            status_text.text("🎬 Procesando video... Esto puede tomar varios minutos")
            progress_bar.progress(40)
            
            start_time = time.time()
            
            stats = processor.process_video(
                input_path=input_path,
                output_path=output_path,
                show_progress=False,
                draw_trails=draw_trails,
                trail_length=trail_length
            )
            
            processing_time = time.time() - start_time
            
            progress_bar.progress(100)
            status_text.text("✅ Procesamiento completado!")
            
            # Mostrar resultados
            st.success(f"Video procesado exitosamente en {processing_time:.2f} segundos")
            
            st.markdown("---")
            st.subheader("📊 Estadísticas del Procesamiento")
            
            # Métricas en columnas
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Objetos Únicos",
                    stats['unique_objects'],
                    help="Número total de objetos diferentes detectados"
                )
            
            with col2:
                st.metric(
                    "Total Detecciones",
                    stats['total_detections'],
                    help="Número total de detecciones en todos los frames"
                )
            
            with col3:
                st.metric(
                    "Frames Procesados",
                    stats['total_frames'],
                    help="Número total de frames del video"
                )
            
            with col4:
                st.metric(
                    "Duración Promedio",
                    f"{stats['avg_track_duration']:.1f}",
                    help="Frames promedio que un objeto fue trackeado"
                )
            
            # Top objetos por duración
            if stats['track_durations']:
                st.markdown("---")
                st.subheader("🏆 Top 10 Objetos por Duración")
                
                sorted_tracks = sorted(
                    stats['track_durations'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
                
                # Crear tabla
                track_data = {
                    "ID": [f"Track {tid}" for tid, _ in sorted_tracks],
                    "Duración (frames)": [duration for _, duration in sorted_tracks],
                    "Porcentaje del video": [
                        f"{(duration / stats['total_frames']) * 100:.1f}%"
                        for _, duration in sorted_tracks
                    ]
                }
                
                st.table(track_data)
            
            # Mostrar video procesado
            st.markdown("---")
            st.subheader("🎥 Video Procesado")
            
            with open(output_path, 'rb') as video_file:
                video_bytes = video_file.read()
                st.video(video_bytes)
            
            # Botón de descarga
            st.download_button(
                label="⬇️ Descargar Video Procesado",
                data=video_bytes,
                file_name=f"tracked_{uploaded_file.name}",
                mime="video/mp4",
                use_container_width=True
            )
            
        except Exception as e:
            st.error(f"❌ Error durante el procesamiento: {str(e)}")
            st.exception(e)
        
        finally:
            # Limpiar archivos temporales
            try:
                Path(input_path).unlink(missing_ok=True)
                Path(output_path).unlink(missing_ok=True)
            except:
                pass

else:
    # Mensaje de bienvenida
    st.info("👆 Sube un video para comenzar el procesamiento")
    
    st.markdown("---")
    st.subheader("📖 Cómo usar")
    
    st.markdown("""
    1. **Configura los parámetros** en el panel lateral:
       - Selecciona el tamaño del modelo (más grande = más preciso pero más lento)
       - Ajusta el umbral de confianza (más alto = menos falsos positivos)
       - Activa/desactiva estelas de movimiento
       - Selecciona qué clases detectar
    
    2. **Sube un video** usando el botón de arriba
    
    3. **Haz clic en "Procesar Video"** y espera
    
    4. **Revisa los resultados**:
       - Estadísticas del procesamiento
       - Video con objetos trackeados
       - Descarga el video procesado
    
    ---
    
    ### 🎯 Clases Detectables
    
    El sistema puede detectar 80 clases diferentes incluyendo:
    - Personas
    - Vehículos (autos, motos, buses, camiones)
    - Animales (perros, gatos, pájaros, etc.)
    - Objetos comunes (mochilas, paraguas, etc.)
    
    Para ver la lista completa de clases COCO, visita la [documentación de COCO](https://cocodataset.org/).
    """)
    
    # Ejemplo de uso
    st.markdown("---")
    st.subheader("💡 Casos de Uso")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🏪 Retail**
        - Contar visitantes
        - Analizar flujo de clientes
        - Heatmaps de movimiento
        """)
    
    with col2:
        st.markdown("""
        **🚗 Tráfico**
        - Monitoreo vehicular
        - Detección de congestión
        - Estadísticas de flujo
        """)
    
    with col3:
        st.markdown("""
        **🔒 Seguridad**
        - Vigilancia perimetral
        - Detección de intrusos
        - Tracking de objetos
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Object Tracking System v1.0.0 | Powered by YOLOv8 + ByteTrack</p>
    </div>
    """,
    unsafe_allow_html=True
)