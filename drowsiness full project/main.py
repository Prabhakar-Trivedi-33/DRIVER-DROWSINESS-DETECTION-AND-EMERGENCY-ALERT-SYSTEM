"""
Advanced Driver Drowsiness Detection System
Using YOLOv8 + MediaPipe for comprehensive detection
Features: Eye tracking, Yawn detection, Head pose, Logging, Statistics
"""

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from pygame import mixer
import time
import datetime
import json
import os
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple
import threading


# ==================== CONFIGURATION ====================
@dataclass
class Config:
    # Detection thresholds
    EAR_THRESHOLD_SLEEP: float = 0.21      # Eye Aspect Ratio for sleep
    EAR_THRESHOLD_DROWSY: float = 0.25     # EAR for drowsy state
    MAR_THRESHOLD: float = 0.6             # Mouth Aspect Ratio for yawn
    HEAD_TILT_THRESHOLD: float = 15.0      # Head tilt angle threshold
    
    # Frame counters for state confirmation
    SLEEP_FRAMES: int = 20                 # Frames to confirm sleeping
    DROWSY_FRAMES: int = 15                # Frames to confirm drowsy
    YAWN_FRAMES: int = 10                  # Frames to confirm yawning
    
    # Alert settings
    ALERT_COOLDOWN: float = 3.0            # Seconds between alerts
    AUDIO_FILE: str = "alert.wav"          # Alert sound file
    
    # Logging
    ENABLE_LOGGING: bool = True
    LOG_FILE: str = "drowsiness_log.json"
    
    # Display
    SHOW_LANDMARKS: bool = True
    SHOW_FPS: bool = True
    SHOW_STATISTICS: bool = True
    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 720


# ==================== UTILITY CLASSES ====================
class FPSCounter:
    def __init__(self, avg_frames: int = 30):
        self.timestamps = deque(maxlen=avg_frames)
    
    def update(self) -> float:
        self.timestamps.append(time.time())
        if len(self.timestamps) < 2:
            return 0.0
        return len(self.timestamps) / (self.timestamps[-1] - self.timestamps[0])


class AlertManager:
    def __init__(self, config: Config):
        self.config = config
        self.last_alert_time = 0
        self.alert_count = 0
        self._init_audio()
    
    def _init_audio(self):
        try:
            mixer.init()
            if os.path.exists(self.config.AUDIO_FILE):
                mixer.music.load(self.config.AUDIO_FILE)
                self.audio_available = True
            else:
                print(f"[WARNING] Audio file '{self.config.AUDIO_FILE}' not found")
                self.audio_available = False
        except Exception as e:
            print(f"[WARNING] Audio initialization failed: {e}")
            self.audio_available = False
    
    def trigger_alert(self, alert_type: str) -> bool:
        current_time = time.time()
        if current_time - self.last_alert_time >= self.config.ALERT_COOLDOWN:
            self.last_alert_time = current_time
            self.alert_count += 1
            
            # Play sound in separate thread to avoid blocking
            if self.audio_available:
                threading.Thread(target=self._play_sound, daemon=True).start()
            
            return True
        return False
    
    def _play_sound(self):
        try:
            if not mixer.music.get_busy():
                mixer.music.play()
        except Exception:
            pass


class SessionLogger:
    def __init__(self, config: Config):
        self.config = config
        self.session_start = datetime.datetime.now()
        self.events = []
        self.stats = {
            "total_drowsy_events": 0,
            "total_sleep_events": 0,
            "total_yawn_events": 0,
            "total_alerts": 0
        }
    
    def log_event(self, event_type: str, details: dict = None):
        if not self.config.ENABLE_LOGGING:
            return
        
        event = {
            "timestamp": datetime.datetime.now().isoformat(),
            "type": event_type,
            "details": details or {}
        }
        self.events.append(event)
        
        if event_type in self.stats:
            self.stats[f"total_{event_type}_events"] += 1
    
    def save_session(self):
        if not self.config.ENABLE_LOGGING:
            return
        
        session_data = {
            "session_start": self.session_start.isoformat(),
            "session_end": datetime.datetime.now().isoformat(),
            "statistics": self.stats,
            "events": self.events
        }
        
        try:
            with open(self.config.LOG_FILE, 'w') as f:
                json.dump(session_data, f, indent=2)
            print(f"[INFO] Session log saved to {self.config.LOG_FILE}")
        except Exception as e:
            print(f"[ERROR] Failed to save log: {e}")


# ==================== DETECTION CLASSES ====================
class FaceMeshDetector:
    """MediaPipe Face Mesh for landmark detection"""
    
    # Landmark indices for facial features
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    MOUTH = [61, 291, 0, 17, 39, 181, 269, 405]
    NOSE_TIP = 1
    CHIN = 152
    LEFT_EYE_CORNER = 263
    RIGHT_EYE_CORNER = 33
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
    
    def process(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Process frame and return landmarks"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            h, w = frame.shape[:2]
            
            points = np.array([
                [lm.x * w, lm.y * h, lm.z * w]
                for lm in landmarks.landmark
            ])
            return points
        return None
    
    def draw_landmarks(self, frame: np.ndarray, landmarks: np.ndarray):
        """Draw eye and mouth landmarks on frame"""
        # Draw eye landmarks
        for idx in self.LEFT_EYE + self.RIGHT_EYE:
            pt = tuple(landmarks[idx][:2].astype(int))
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)
        
        # Draw mouth landmarks
        for idx in self.MOUTH:
            pt = tuple(landmarks[idx][:2].astype(int))
            cv2.circle(frame, pt, 2, (255, 0, 255), -1)


class DrowsinessAnalyzer:
    """Analyze facial features for drowsiness indicators"""
    
    def __init__(self, config: Config):
        self.config = config
    
    @staticmethod
    def compute_distance(p1: np.ndarray, p2: np.ndarray) -> float:
        return np.linalg.norm(p1 - p2)
    
    def compute_ear(self, landmarks: np.ndarray, eye_indices: list) -> float:
        """Calculate Eye Aspect Ratio"""
        pts = landmarks[eye_indices][:, :2]
        
        # Vertical distances
        v1 = self.compute_distance(pts[1], pts[5])
        v2 = self.compute_distance(pts[2], pts[4])
        
        # Horizontal distance
        h = self.compute_distance(pts[0], pts[3])
        
        if h == 0:
            return 0.3
        
        ear = (v1 + v2) / (2.0 * h)
        return ear
    
    def compute_mar(self, landmarks: np.ndarray) -> float:
        """Calculate Mouth Aspect Ratio for yawn detection"""
        mouth_pts = landmarks[FaceMeshDetector.MOUTH][:, :2]
        
        # Vertical distance (lip opening)
        v1 = self.compute_distance(mouth_pts[2], mouth_pts[3])
        v2 = self.compute_distance(mouth_pts[4], mouth_pts[5])
        v3 = self.compute_distance(mouth_pts[6], mouth_pts[7])
        
        # Horizontal distance (mouth width)
        h = self.compute_distance(mouth_pts[0], mouth_pts[1])
        
        if h == 0:
            return 0.0
        
        mar = (v1 + v2 + v3) / (2.0 * h)
        return mar
    
    def compute_head_pose(self, landmarks: np.ndarray) -> Tuple[float, float]:
        """Estimate head tilt angles"""
        nose = landmarks[FaceMeshDetector.NOSE_TIP][:2]
        chin = landmarks[FaceMeshDetector.CHIN][:2]
        left_eye = landmarks[FaceMeshDetector.LEFT_EYE_CORNER][:2]
        right_eye = landmarks[FaceMeshDetector.RIGHT_EYE_CORNER][:2]
        
        # Head tilt (roll)
        eye_center = (left_eye + right_eye) / 2
        delta = right_eye - left_eye
        roll = np.degrees(np.arctan2(delta[1], delta[0]))
        
        # Head nod (pitch) - simplified
        face_height = self.compute_distance(nose, chin)
        eye_nose_dist = self.compute_distance(eye_center, nose)
        pitch = (eye_nose_dist / face_height) * 90 - 45 if face_height > 0 else 0
        
        return roll, pitch


# ==================== MAIN DETECTION SYSTEM ====================
class DrowsinessDetectionSystem:
    """Main system orchestrating all detection components"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        
        # Initialize components
        print("[INFO] Initializing YOLOv8 face detector...")
        self.face_detector = self._init_yolo()
        
        print("[INFO] Initializing MediaPipe Face Mesh...")
        self.mesh_detector = FaceMeshDetector()
        
        self.analyzer = DrowsinessAnalyzer(self.config)
        self.alert_manager = AlertManager(self.config)
        self.logger = SessionLogger(self.config)
        self.fps_counter = FPSCounter()
        
        # State tracking
        self.state = "Active"
        self.state_color = (0, 255, 0)
        self.counters = {"sleep": 0, "drowsy": 0, "yawn": 0, "active": 0}
        self.metrics = {"ear": 0.0, "mar": 0.0, "roll": 0.0, "pitch": 0.0}
        
        print("[INFO] System initialized successfully!")
    
    def _init_yolo(self) -> YOLO:
        """Initialize YOLOv8 face detection model"""
        model_path = "yolov8n-face.pt"
        
        # Try to download from HuggingFace if not exists
        if not os.path.exists(model_path):
            try:
                from huggingface_hub import hf_hub_download
                print("[INFO] Downloading YOLOv8-Face model from HuggingFace...")
                model_path = hf_hub_download(
                    repo_id="arnabdhar/YOLOv8-Face-Detection",
                    filename="model.pt"
                )
            except ImportError:
                print("[INFO] Using default YOLOv8n model...")
                model_path = "yolov8n.pt"
        
        return YOLO(model_path)
    
    def _update_state(self, left_ear: float, right_ear: float, 
                      mar: float, pitch: float):
        """Update drowsiness state based on metrics"""
        avg_ear = (left_ear + right_ear) / 2
        
        # Check for sleep (eyes closed)
        if avg_ear < self.config.EAR_THRESHOLD_SLEEP:
            self.counters["sleep"] += 1
            self.counters["drowsy"] = 0
            self.counters["active"] = 0
            
            if self.counters["sleep"] > self.config.SLEEP_FRAMES:
                self.state = "⚠️ SLEEPING!"
                self.state_color = (0, 0, 255)
                if self.alert_manager.trigger_alert("sleep"):
                    self.logger.log_event("sleep", {"ear": avg_ear})
        
        # Check for drowsiness
        elif avg_ear < self.config.EAR_THRESHOLD_DROWSY:
            self.counters["sleep"] = 0
            self.counters["drowsy"] += 1
            self.counters["active"] = 0
            
            if self.counters["drowsy"] > self.config.DROWSY_FRAMES:
                self.state = "😴 Drowsy"
                self.state_color = (0, 165, 255)
                if self.alert_manager.trigger_alert("drowsy"):
                    self.logger.log_event("drowsy", {"ear": avg_ear})
        
        # Check for yawning
        elif mar > self.config.MAR_THRESHOLD:
            self.counters["yawn"] += 1
            if self.counters["yawn"] > self.config.YAWN_FRAMES:
                self.state = "🥱 Yawning"
                self.state_color = (255, 165, 0)
                if self.alert_manager.trigger_alert("yawn"):
                    self.logger.log_event("yawn", {"mar": mar})
        
        # Active state
        else:
            self.counters = {"sleep": 0, "drowsy": 0, "yawn": 0, "active": 0}
            self.state = "✓ Active"
            self.state_color = (0, 255, 0)
    
    def _draw_ui(self, frame: np.ndarray):
        """Draw user interface elements"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay for status bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Main status
        cv2.putText(frame, self.state, (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, self.state_color, 3)
        
        # Metrics display
        if self.config.SHOW_STATISTICS:
            metrics_text = (f"EAR: {self.metrics['ear']:.2f} | "
                          f"MAR: {self.metrics['mar']:.2f} | "
                          f"Tilt: {self.metrics['roll']:.1f}°")
            cv2.putText(frame, metrics_text, (20, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # FPS display
        if self.config.SHOW_FPS:
            fps = self.fps_counter.update()
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Alert counter
        cv2.putText(frame, f"Alerts: {self.alert_manager.alert_count}", 
                   (w - 120, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        
        # Progress bars for EAR
        self._draw_progress_bar(frame, 20, h - 60, 200, 15, 
                               self.metrics['ear'], 0.35, "EAR")
    
    def _draw_progress_bar(self, frame, x, y, w, h, 
                           value, max_val, label):
        """Draw a progress bar for metrics"""
        # Background
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 50), -1)
        
        # Fill
        fill_w = int((min(value, max_val) / max_val) * w)
        color = (0, 255, 0) if value > self.config.EAR_THRESHOLD_DROWSY else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + fill_w, y + h), color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)
        
        # Label
        cv2.putText(frame, label, (x + w + 10, y + h - 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame"""
        # YOLOv8 face detection
        results = self.face_detector(frame, conf=0.5, verbose=False)
        
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                # Get largest face
                areas = [(box.xyxy[0][2] - box.xyxy[0][0]) * 
                        (box.xyxy[0][3] - box.xyxy[0][1]) 
                        for box in result.boxes]
                largest_idx = np.argmax(areas)
                box = result.boxes[largest_idx]
                
                # Draw face box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), self.state_color, 2)
        
        # MediaPipe landmark detection
        landmarks = self.mesh_detector.process(frame)
        
        if landmarks is not None:
            # Calculate metrics
            left_ear = self.analyzer.compute_ear(
                landmarks, FaceMeshDetector.LEFT_EYE)
            right_ear = self.analyzer.compute_ear(
                landmarks, FaceMeshDetector.RIGHT_EYE)
            mar = self.analyzer.compute_mar(landmarks)
            roll, pitch = self.analyzer.compute_head_pose(landmarks)
            
            # Store metrics
            self.metrics = {
                "ear": (left_ear + right_ear) / 2,
                "mar": mar,
                "roll": roll,
                "pitch": pitch
            }
            
            # Update state
            self._update_state(left_ear, right_ear, mar, pitch)
            
            # Draw landmarks
            if self.config.SHOW_LANDMARKS:
                self.mesh_detector.draw_landmarks(frame, landmarks)
        
        # Draw UI
        self._draw_ui(frame)
        
        return frame
    
    def run(self, source: int = 0):
        """Run the detection system"""
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.WINDOW_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.WINDOW_HEIGHT)
        
        print("\n" + "="*50)
        print("DROWSINESS DETECTION SYSTEM RUNNING")
        print("="*50)
        print("Press 'Q' or ESC to quit")
        print("Press 'S' to save screenshot")
        print("Press 'L' to toggle landmarks")
        print("="*50 + "\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to read from camera")
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Display
                cv2.imshow("Drowsiness Detection - YOLOv8", processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    break
                elif key == ord('s'):  # Screenshot
                    filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"[INFO] Screenshot saved: {filename}")
                elif key == ord('l'):  # Toggle landmarks
                    self.config.SHOW_LANDMARKS = not self.config.SHOW_LANDMARKS
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.logger.save_session()
            print("\n[INFO] System shutdown complete")


# ==================== ENTRY POINT ====================
if __name__ == "__main__":
    # Custom configuration
    config = Config(
        EAR_THRESHOLD_SLEEP=0.20,
        EAR_THRESHOLD_DROWSY=0.25,
        MAR_THRESHOLD=0.6,
        SLEEP_FRAMES=15,
        DROWSY_FRAMES=12,
        ALERT_COOLDOWN=2.5,
        AUDIO_FILE="alert.mp3",
        ENABLE_LOGGING=True,
        SHOW_LANDMARKS=True,
        SHOW_FPS=True
    )
    
    # Initialize and run system
    system = DrowsinessDetectionSystem(config)
    system.run(source="video2.mp4")  # 0 for default webcam
