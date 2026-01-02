"""
Detector de objetos usando YOLOv8
"""

from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path


class ObjectDetector:
    """Wrapper para YOLOv8 que facilita la detección de objetos."""
    
    def __init__(
        self, 
        model_name: str = "yolov8n.pt",
        conf_threshold: float = 0.5,
        device: str = None
    ):
        """
        Inicializa el detector.
        
        Args:
            model_name: yolov8n.pt (nano), yolov8s.pt (small), etc.
            conf_threshold: Confianza mínima para detecciones (0-1)
            device: 'cuda' para GPU, 'cpu' para CPU, None para auto
        """
        print(f"Inicializando detector {model_name}...")
        
        # Cargar modelo (se descarga automáticamente si no existe)
        self.model = YOLO(model_name)
        
        # Configuración
        self.conf_threshold = conf_threshold
        self.device = device if device else ('cuda' if self._check_gpu() else 'cpu')
        
        print(f"Detector cargado en: {self.device}")
        print(f"Clases disponibles: {len(self.model.names)}")
        
    def _check_gpu(self) -> bool:
        """Verifica si CUDA está disponible."""
        import torch
        return torch.cuda.is_available()
    
    def detect(
        self, 
        frame: np.ndarray,
        classes: List[int] = None
    ) -> List[Dict]:
        """
        Detecta objetos en un frame.
        
        Args:
            frame: Imagen BGR (numpy array)
            classes: IDs de clases a detectar. Ej: [0] solo personas
                    None = todas las clases
        
        Returns:
            Lista de detecciones:
            [{
                'bbox': [x1, y1, x2, y2],
                'confidence': float,
                'class_id': int,
                'class_name': str
            }, ...]
        """
        # Inferencia
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            classes=classes,
            device=self.device,
            verbose=False
        )
        
        # Parsear resultados
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                
                detection = {
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': class_name
                }
                
                detections.append(detection)
        
        return detections
    
    def draw_detections(
        self, 
        frame: np.ndarray, 
        detections: List[Dict],
        show_conf: bool = True
    ) -> np.ndarray:
        """
        Dibuja las detecciones en el frame.
        
        Args:
            frame: Imagen original
            detections: Lista de detecciones del método detect()
            show_conf: Mostrar confianza en el label
        
        Returns:
            Frame con bounding boxes dibujados
        """
        frame_copy = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']
            
            # Color consistente por clase
            color = self._get_color(det['class_id'])
            
            # Bounding box
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
            
            # Label
            if show_conf:
                label = f"{class_name}: {confidence:.2f}"
            else:
                label = class_name
            
            # Fondo del texto
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame_copy,
                (x1, y1 - label_height - 10),
                (x1 + label_width, y1),
                color,
                -1
            )
            
            # Texto
            cv2.putText(
                frame_copy,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        return frame_copy
    
    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        """Genera color consistente para cada clase."""
        np.random.seed(class_id)
        return tuple(np.random.randint(0, 255, 3).tolist())
    
    def get_class_names(self) -> Dict[int, str]:
        """Retorna diccionario completo de clases."""
        return self.model.names


# ==================== PRUEBA ====================

def test_detector():
    """Función de prueba del detector."""
    import urllib.request
    
    print("\n" + "="*50)
    print(" PRUEBA DEL DETECTOR")
    print("="*50 + "\n")
    
    # Descargar imagen de prueba
    test_image_url = "https://ultralytics.com/images/bus.jpg"
    test_image_path = "test_image.jpg"
    
    print("Descargando imagen de prueba...")
    urllib.request.urlretrieve(test_image_url, test_image_path)
    
    # Cargar imagen
    frame = cv2.imread(test_image_path)
    print(f"Imagen cargada: {frame.shape}")
    
    # Crear detector
    detector = ObjectDetector(model_name="yolov8n.pt", conf_threshold=0.3)
    
    # Detectar objetos
    print("\nDetectando objetos...")
    detections = detector.detect(frame)
    
    print(f"\nSe detectaron {len(detections)} objetos:")
    for det in detections:
        print(f"   - {det['class_name']}: {det['confidence']:.2f}")
    
    # Dibujar detecciones
    frame_with_boxes = detector.draw_detections(frame, detections)
    
    # Guardar resultado
    output_path = "test_output.jpg"
    cv2.imwrite(output_path, frame_with_boxes)
    print(f"\nResultado guardado en: {output_path}")
    
    # Limpiar
    Path(test_image_path).unlink()
    
    print("\n" + "="*50)
    print("PRUEBA COMPLETADA EXITOSAMENTE!")
    print("="*50 + "\n")


if __name__ == "__main__":
    test_detector()