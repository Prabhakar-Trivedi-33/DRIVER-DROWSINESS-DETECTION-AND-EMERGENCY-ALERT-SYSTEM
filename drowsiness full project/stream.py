"""
Driver Drowsiness Detection System with Streamlit
Features: Real-time detection, Email alerts, Sound alerts
"""

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
import streamlit as st
from pygame import mixer
import time
import datetime
import json
import os
from collections import deque
import threading
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import ssl
from dataclasses import dataclass
from typing import Optional


# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Drowsiness Detection System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================== CONFIGURATION ====================
@dataclass
class Config:
    # Detection thresholds
    EAR_THRESHOLD_SLEEP: float = 0.21
    EAR_THRESHOLD_DROWSY: float = 0.25
    MAR_THRESHOLD: float = 0.6
    SLEEP_FRAMES: int = 20
    DROWSY_FRAMES: int = 15
    YAWN_FRAMES: int = 10
    
    # Alert settings
    ALERT_COOLDOWN: float = 3.0
    SLEEP_EMAIL_THRESHOLD: float = 20.0
    EMAIL_COOLDOWN: float = 60.0
    AUDIO_FILE: str = "alert.mp3"
    
    # Email configuration
    SENDER_EMAIL: str = ""
    SENDER_PASSWORD: str = ""
    RECEIVER_EMAIL: str = ""


# ==================== EMAIL NOTIFIER ====================
class EmailNotifier:
    def __init__(self, config: Config):
        self.config = config
        self.last_email_time = 0
        self.email_count = 0
    
    def send_alert(self, duration: float):
        current_time = time.time()
        if current_time - self.last_email_time < self.config.EMAIL_COOLDOWN:
            return False
        
        self.last_email_time = current_time
        self.email_count += 1
        
        threading.Thread(
            target=self._send_email_async,
            args=(duration,),
            daemon=True
        ).start()
        
        return True
    
    def _send_email_async(self, duration: float):
        try:
            message = MIMEMultipart("alternative")
            message["Subject"] = "⚠️ DRIVER DROWSINESS ALERT"
            message["From"] = self.config.SENDER_EMAIL
            message["To"] = self.config.RECEIVER_EMAIL
            
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            html = f"""
            <html>
              <body style="font-family: Arial, sans-serif;">
                <div style="background-color: #ff4444; color: white; padding: 20px;">
                  <h2>⚠️ DROWSINESS ALERT</h2>
                </div>
                <div style="padding: 20px;">
                  <p><strong>Timestamp:</strong> {timestamp}</p>
                  <p><strong>Duration:</strong> {duration:.1f} seconds</p>
                  <hr>
                  <p style="color: #ff4444; font-size: 16px;">
                    <strong>Driver has been sleeping for {duration:.0f} seconds!</strong>
                  </p>
                  <p>Immediate attention required!</p>
                </div>
              </body>
            </html>
            """
            
            message.attach(MIMEText(html, "html"))
            
            context = ssl.create_default_context()
            with smtplib.SMTP("smtp.gmail.com", 587) as server:
                server.starttls(context=context)
                server.login(self.config.SENDER_EMAIL, self.config.SENDER_PASSWORD)
                server.sendmail(self.config.SENDER_EMAIL, self.config.RECEIVER_EMAIL, message.as_string())
            
            print(f"✅ Email sent (Alert #{self.email_count})")
        except Exception as e:
            print(f"❌ Email error: {e}")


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
        self.audio_available = False
        self._init_audio()
    
    def _init_audio(self):
        try:
            # Initialize pygame mixer with proper settings for MP3
            mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            
            # Check if audio file exists
            if os.path.exists(self.config.AUDIO_FILE):
                self.audio_available = True
                print(f"✅ Audio file loaded: {self.config.AUDIO_FILE}")
            else:
                # Try alternative file names
                for alt_file in ["alert.wav", "alarm.mp3", "beep.mp3", "sound.mp3"]:
                    if os.path.exists(alt_file):
                        self.config.AUDIO_FILE = alt_file
                        self.audio_available = True
                        print(f"✅ Using audio file: {alt_file}")
                        break
                else:
                    print(f"⚠️ Audio file not found: {self.config.AUDIO_FILE}")
                    self.audio_available = False
        except Exception as e:
            print(f"⚠️ Audio initialization error: {e}")
            self.audio_available = False
    
    def trigger_alert(self) -> bool:
        current_time = time.time()
        if current_time - self.last_alert_time >= self.config.ALERT_COOLDOWN:
            self.last_alert_time = current_time
            self.alert_count += 1
            
            if self.audio_available:
                threading.Thread(target=self._play_sound, daemon=True).start()
            
            return True
        return False
    
    def _play_sound(self):
        try:
            # Load and play the audio file
            mixer.music.load(self.config.AUDIO_FILE)
            mixer.music.play()
            
            # Wait for sound to finish playing
            while mixer.music.get_busy():
                time.sleep(0.1)
        except Exception as e:
            print(f"⚠️ Audio playback error: {e}")


# ==================== DETECTION CLASSES ====================
class FaceMeshDetector:
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    MOUTH = [61, 291, 0, 17, 39, 181, 269, 405]
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def process(self, frame: np.ndarray) -> Optional[np.ndarray]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            h, w = frame.shape[:2]
            points = np.array([
                [lm.x * w, lm.y * h, lm.z * w]
                for lm in results.multi_face_landmarks[0].landmark
            ])
            return points
        return None
    
    def draw_landmarks(self, frame: np.ndarray, landmarks: np.ndarray):
        for idx in self.LEFT_EYE + self.RIGHT_EYE:
            pt = tuple(landmarks[idx][:2].astype(int))
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)
        
        for idx in self.MOUTH:
            pt = tuple(landmarks[idx][:2].astype(int))
            cv2.circle(frame, pt, 2, (255, 0, 255), -1)


class DrowsinessAnalyzer:
    def __init__(self, config: Config):
        self.config = config
    
    @staticmethod
    def compute_distance(p1, p2):
        return np.linalg.norm(p1 - p2)
    
    def compute_ear(self, landmarks: np.ndarray, eye_indices: list) -> float:
        pts = landmarks[eye_indices][:, :2]
        v1 = self.compute_distance(pts[1], pts[5])
        v2 = self.compute_distance(pts[2], pts[4])
        h = self.compute_distance(pts[0], pts[3])
        return (v1 + v2) / (2.0 * h) if h > 0 else 0.3
    
    def compute_mar(self, landmarks: np.ndarray) -> float:
        mouth_pts = landmarks[FaceMeshDetector.MOUTH][:, :2]
        v1 = self.compute_distance(mouth_pts[2], mouth_pts[3])
        v2 = self.compute_distance(mouth_pts[4], mouth_pts[5])
        v3 = self.compute_distance(mouth_pts[6], mouth_pts[7])
        h = self.compute_distance(mouth_pts[0], mouth_pts[1])
        return (v1 + v2 + v3) / (2.0 * h) if h > 0 else 0.0


# ==================== MAIN SYSTEM ====================
class DrowsinessDetectionSystem:
    def __init__(self, config: Config):
        self.config = config
        self.face_detector = self._init_yolo()
        self.mesh_detector = FaceMeshDetector()
        self.analyzer = DrowsinessAnalyzer(config)
        self.alert_manager = AlertManager(config)
        self.email_notifier = EmailNotifier(config)
        self.fps_counter = FPSCounter()
        
        self.state = "Active"
        self.state_color = (0, 255, 0)
        self.counters = {"sleep": 0, "drowsy": 0, "yawn": 0}
        self.metrics = {"ear": 0.0, "mar": 0.0}
        self.sleep_start_time = None
        self.email_sent = False
    
    def _init_yolo(self):
        try:
            return YOLO("yolov8n-face.pt")
        except Exception:
            return YOLO("yolov8n.pt")
    
    def _update_state(self, avg_ear: float, mar: float):
        current_time = time.time()
        
        if avg_ear < self.config.EAR_THRESHOLD_SLEEP:
            self.counters["sleep"] += 1
            self.counters["drowsy"] = 0
            
            if self.sleep_start_time is None:
                self.sleep_start_time = current_time
                self.email_sent = False
            
            if self.counters["sleep"] > self.config.SLEEP_FRAMES:
                self.state = "⚠️ SLEEPING!"
                self.state_color = (0, 0, 255)
                self.alert_manager.trigger_alert()
                
                sleep_duration = current_time - self.sleep_start_time
                if sleep_duration >= self.config.SLEEP_EMAIL_THRESHOLD and not self.email_sent:
                    if self.email_notifier.send_alert(sleep_duration):
                        self.email_sent = True
        
        elif avg_ear < self.config.EAR_THRESHOLD_DROWSY:
            self.counters["sleep"] = 0
            self.counters["drowsy"] += 1
            self.sleep_start_time = None
            
            if self.counters["drowsy"] > self.config.DROWSY_FRAMES:
                self.state = "😴 Drowsy"
                self.state_color = (0, 165, 255)
                self.alert_manager.trigger_alert()
        
        elif mar > self.config.MAR_THRESHOLD:
            self.counters["yawn"] += 1
            self.sleep_start_time = None
            if self.counters["yawn"] > self.config.YAWN_FRAMES:
                self.state = "🥱 Yawning"
                self.state_color = (255, 165, 0)
                self.alert_manager.trigger_alert()
        
        else:
            self.counters = {"sleep": 0, "drowsy": 0, "yawn": 0}
            self.state = "✓ Active"
            self.state_color = (0, 255, 0)
            self.sleep_start_time = None
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        # YOLO detection
        results = self.face_detector(frame, conf=0.5, verbose=False)
        
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                box = result.boxes[0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), self.state_color, 2)
        
        # MediaPipe landmarks
        landmarks = self.mesh_detector.process(frame)
        
        if landmarks is not None:
            left_ear = self.analyzer.compute_ear(landmarks, FaceMeshDetector.LEFT_EYE)
            right_ear = self.analyzer.compute_ear(landmarks, FaceMeshDetector.RIGHT_EYE)
            mar = self.analyzer.compute_mar(landmarks)
            
            avg_ear = (left_ear + right_ear) / 2
            self.metrics = {"ear": avg_ear, "mar": mar}
            
            self._update_state(avg_ear, mar)
            self.mesh_detector.draw_landmarks(frame, landmarks)
        
        # Draw UI
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        cv2.putText(frame, self.state, (10, 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.3, self.state_color, 3)
        
        if self.sleep_start_time:
            duration = time.time() - self.sleep_start_time
            cv2.putText(frame, f"Sleep: {duration:.1f}s", (10, h - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        fps = self.fps_counter.update()
        cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Alerts: {self.alert_manager.alert_count}", 
                   (w - 120, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        
        return frame


# ==================== STREAMLIT APP ====================
def main():
    # Custom CSS - Compact layout
    st.markdown("""
        <style>
        .stApp {background-color: #f0f2f6;}
        .main-header {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            padding: 15px;
            border-radius: 10px;
            color: white;
            text-align: center;
            margin-bottom: 15px;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 0rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Compact Header
    st.markdown("""
        <div class="main-header">
            <h2 style="margin:0;">🚗 Driver Drowsiness Detection System</h2>
        </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'system' not in st.session_state:
        config = Config()
        st.session_state.system = DrowsinessDetectionSystem(config)
    
    # Main content - Compact layout
    col1, col2 = st.columns([2.5, 1])
    
    with col1:
        st.subheader("📺 Live Feed")
        FRAME_WINDOW = st.empty()
    
    with col2:
        st.subheader("📊 Metrics")
        status_placeholder = st.empty()
        ear_placeholder = st.empty()
        mar_placeholder = st.empty()
        alerts_placeholder = st.empty()
        emails_placeholder = st.empty()
    
    # Control buttons
    col_btn1, col_btn2 = st.columns(2)
    
    with col_btn1:
        run = st.button("▶️ START DETECTION", use_container_width=True, type="primary")
    
    with col_btn2:
        stop = st.button("⏹️ STOP", use_container_width=True)
    
    # Main detection loop
    if run:
        try:
            # Initialize camera with index 0
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("❌ Failed to open camera! Make sure camera is connected and not used by another app.")
                return
            
            # Set camera properties for optimal size
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            
            st.success("✅ Camera started!")
            
            # Processing loop
            while cap.isOpened() and not stop:
                ret, frame = cap.read()
                
                if not ret:
                    st.warning("Camera disconnected")
                    break
                
                # Process frame
                processed_frame = st.session_state.system.process_frame(frame)
                
                # Convert to RGB and display with fixed width
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                FRAME_WINDOW.image(frame_rgb, channels="RGB", width=960)
                
                # Update metrics
                with status_placeholder.container():
                    state = st.session_state.system.state
                    if "SLEEPING" in state:
                        st.error(f"🚨 {state}")
                    elif "Drowsy" in state:
                        st.warning(f"⚠️ {state}")
                    elif "Yawning" in state:
                        st.info(f"😴 {state}")
                    else:
                        st.success(f"✅ {state}")
                
                ear_placeholder.metric("👁️ EAR", f"{st.session_state.system.metrics['ear']:.3f}")
                mar_placeholder.metric("👄 MAR", f"{st.session_state.system.metrics['mar']:.3f}")
                alerts_placeholder.metric("🔔 Alerts", st.session_state.system.alert_manager.alert_count)
                emails_placeholder.metric("📧 Emails", st.session_state.system.email_notifier.email_count)
                
                time.sleep(0.03)
            
            cap.release()
            st.info("Detection stopped")
            
        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
