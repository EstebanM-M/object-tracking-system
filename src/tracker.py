"""
Object Tracker usando ByteTrack algorithm
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
from filterpy.kalman import KalmanFilter


class Track:
    """Representa un objeto siendo rastreado."""
    
    # Contador global de IDs
    _next_id = 1
    
    def __init__(self, bbox: List[int], class_id: int, class_name: str):
        """
        Args:
            bbox: [x1, y1, x2, y2]
            class_id: ID de la clase del objeto
            class_name: Nombre de la clase
        """
        self.id = Track._next_id
        Track._next_id += 1
        
        self.bbox = bbox
        self.class_id = class_id
        self.class_name = class_name
        
        # Kalman Filter para predecir posición
        self.kf = self._init_kalman_filter(bbox)
        
        # Tracking state
        self.hits = 1  # Frames consecutivos detectado
        self.age = 1   # Frames totales desde creación
        self.time_since_update = 0  # Frames sin actualización
        
    def _init_kalman_filter(self, bbox: List[int]) -> KalmanFilter:
        """Inicializa Kalman Filter para tracking."""
        # State: [x_center, y_center, area, aspect_ratio, dx, dy, da, dar]
        kf = KalmanFilter(dim_x=8, dim_z=4)
        
        # State transition matrix
        kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix
        kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ])
        
        # Covariances (más conservadoras para mayor estabilidad)
        kf.P[4:, 4:] *= 100.  # Velocidad inicial incierta
        kf.P *= 10.
        kf.Q[4:, 4:] *= 0.1  # Menos ruido en el proceso
        kf.R *= 10.  # Más confianza en las mediciones
        
        # Initialize state
        state = self._bbox_to_state(bbox)
        kf.x[:4] = state.reshape(-1, 1)
        
        return kf
    
    def _bbox_to_state(self, bbox: List[int]) -> np.ndarray:
        """Convierte bbox [x1,y1,x2,y2] a estado [cx,cy,area,aspect]."""
        x1, y1, x2, y2 = bbox
        
        # Asegurar valores válidos
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # Asegurar tamaño mínimo
        if x2 - x1 < 1:
            x2 = x1 + 1
        if y2 - y1 < 1:
            y2 = y1 + 1
        
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = max(1.0, (x2 - x1) * (y2 - y1))  # Prevenir área cero
        aspect = max(0.1, (x2 - x1) / max((y2 - y1), 1e-6))  # Prevenir división por cero
        
        return np.array([cx, cy, area, aspect])
    
    def _state_to_bbox(self, state: np.ndarray) -> List[int]:
        """Convierte estado [cx,cy,area,aspect] a bbox [x1,y1,x2,y2]."""
        # Aplanar el array si es 2D
        if state.ndim > 1:
            state = state.flatten()
        cx, cy, area, aspect = state[:4]
        
        # Validar y corregir valores
        area = max(area, 1.0)  # Prevenir área negativa o cero
        aspect = max(aspect, 0.1)  # Prevenir aspect ratio inválido
        
        h = np.sqrt(area / aspect)
        w = aspect * h
        
        # Validar que no sean NaN
        if np.isnan(w) or np.isnan(h) or np.isnan(cx) or np.isnan(cy):
            # Retornar bbox anterior si hay NaN
            return self.bbox if hasattr(self, 'bbox') else [0, 0, 1, 1]
        
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        
        # Asegurar valores positivos
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = max(x1 + 1, x2)
        y2 = max(y1 + 1, y2)
        
        return [x1, y1, x2, y2]
    
    def predict(self):
        """Predice la siguiente posición usando Kalman Filter."""
        # Guardar bbox anterior por si la predicción falla
        prev_bbox = self.bbox.copy()
        
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        
        # Intentar obtener nuevo bbox
        new_bbox = self._state_to_bbox(self.kf.x)
        
        # Validar que el bbox sea razonable
        if new_bbox != prev_bbox or not hasattr(self, 'bbox'):
            self.bbox = new_bbox
    
    def update(self, bbox: List[int]):
        """Actualiza el track con nueva detección."""
        self.bbox = bbox
        self.time_since_update = 0
        self.hits += 1
        
        # Update Kalman
        measurement = self._bbox_to_state(bbox)
        self.kf.update(measurement.reshape(-1, 1))


class ByteTracker:
    """
    Implementación simplificada de ByteTrack.
    Maneja asociación de detecciones con tracks existentes.
    """
    
    def __init__(
        self,
        track_threshold: float = 0.5,
        match_threshold: float = 0.8,
        max_age: int = 30
    ):
        """
        Args:
            track_threshold: Confianza mínima para crear nuevo track
            match_threshold: IoU mínimo para asociar detección con track
            max_age: Frames máximos sin detección antes de eliminar track
        """
        self.track_threshold = track_threshold
        self.match_threshold = match_threshold
        self.max_age = max_age
        
        self.tracks: List[Track] = []
        self.frame_count = 0
        
        # Estadísticas
        self.track_history = defaultdict(list)  # ID -> lista de bboxes
        
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Actualiza tracks con nuevas detecciones.
        
        Args:
            detections: Lista de detecciones del detector
            
        Returns:
            Lista de tracks activos con IDs asignados:
            [{
                'track_id': int,
                'bbox': [x1, y1, x2, y2],
                'class_id': int,
                'class_name': str,
                'confidence': float (de la detección)
            }, ...]
        """
        self.frame_count += 1
        
        # Predecir posiciones de tracks existentes
        for track in self.tracks:
            track.predict()
        
        # Separar detecciones por confianza
        high_conf_dets = [d for d in detections if d['confidence'] >= self.track_threshold]
        low_conf_dets = [d for d in detections if d['confidence'] < self.track_threshold]
        
        # Asociar detecciones de alta confianza con tracks
        matched_tracks, unmatched_tracks, unmatched_dets = self._associate(
            self.tracks, high_conf_dets
        )
        
        # Actualizar tracks asociados
        for track_idx, det_idx in matched_tracks:
            self.tracks[track_idx].update(high_conf_dets[det_idx]['bbox'])
        
        # Intentar asociar detecciones de baja confianza con tracks no asociados
        unmatched_track_objs = [self.tracks[i] for i in unmatched_tracks]
        second_matches, _, _ = self._associate(unmatched_track_objs, low_conf_dets)
        
        for track_idx, det_idx in second_matches:
            original_idx = unmatched_tracks[track_idx]
            self.tracks[original_idx].update(low_conf_dets[det_idx]['bbox'])
            unmatched_tracks.remove(original_idx)
        
        # Crear nuevos tracks para detecciones no asociadas (alta confianza)
        for det_idx in unmatched_dets:
            det = high_conf_dets[det_idx]
            new_track = Track(det['bbox'], det['class_id'], det['class_name'])
            self.tracks.append(new_track)
        
        # Eliminar tracks antiguos
        self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
        
        # Construir resultado
        results = []
        for track in self.tracks:
            if track.time_since_update == 0:  # Solo tracks actualizados este frame
                # Guardar en historial
                self.track_history[track.id].append(track.bbox)
                
                results.append({
                    'track_id': track.id,
                    'bbox': track.bbox,
                    'class_id': track.class_id,
                    'class_name': track.class_name
                })
        
        return results
    
    def _associate(
        self,
        tracks: List[Track],
        detections: List[Dict]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Asocia detecciones con tracks usando IoU.
        
        Returns:
            - matched: [(track_idx, det_idx), ...]
            - unmatched_tracks: [track_idx, ...]
            - unmatched_detections: [det_idx, ...]
        """
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))
        
        # Calcular matriz de IoU
        iou_matrix = np.zeros((len(tracks), len(detections)))
        for t, track in enumerate(tracks):
            for d, det in enumerate(detections):
                iou_matrix[t, d] = self._calculate_iou(track.bbox, det['bbox'])
        
        # Greedy matching (simple pero efectivo)
        matched = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_dets = list(range(len(detections)))
        
        while iou_matrix.size > 0 and iou_matrix.max() > self.match_threshold:
            max_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            track_idx, det_idx = max_idx
            
            matched.append((unmatched_tracks[track_idx], unmatched_dets[det_idx]))
            
            # Remover de unmatched
            unmatched_tracks.pop(track_idx)
            unmatched_dets.pop(det_idx)
            
            # Remover de matriz
            iou_matrix = np.delete(iou_matrix, track_idx, axis=0)
            iou_matrix = np.delete(iou_matrix, det_idx, axis=1)
        
        return matched, unmatched_tracks, unmatched_dets
    
    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calcula Intersection over Union entre dos bboxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersección
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Unión
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / max(union, 1e-6)
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas del tracking."""
        active_tracks = [t for t in self.tracks if t.time_since_update == 0]
        
        return {
            'total_tracks_created': Track._next_id - 1,
            'active_tracks': len(active_tracks),
            'frames_processed': self.frame_count,
            'track_history_length': len(self.track_history)
        }
    
    def reset(self):
        """Resetea el tracker."""
        self.tracks = []
        self.track_history.clear()
        self.frame_count = 0
        Track._next_id = 1