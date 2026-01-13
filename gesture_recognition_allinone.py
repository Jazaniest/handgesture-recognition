#!/usr/bin/env python3
"""
Hand Gesture Recognition System - All-in-One Version
Ultra-optimized for low-spec laptops (i3 Gen 7/8, 4GB RAM)
Target: 12-15 FPS

Usage:
    # Training
    python gesture_recognition_allinone.py train "thumbs_up,peace,fist" 150
    
    # Inference
    python gesture_recognition_allinone.py infer model.pkl
    
    # Quick test
    python gesture_recognition_allinone.py test

Dependencies:
    pip install opencv-python mediapipe numpy scikit-learn pyttsx3 psutil joblib
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import sys
import csv
import gc
from pathlib import Path
from collections import deque, Counter
from datetime import datetime

# Optional dependencies
try:
    import pyttsx3
    TTS_AVAILABLE = True
except:
    TTS_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except:
    PSUTIL_AVAILABLE = False

try:
    import joblib
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
    from sklearn.preprocessing import LabelEncoder, MinMaxScaler
    ML_AVAILABLE = True
except:
    ML_AVAILABLE = False
    print("Warning: scikit-learn not available. ML features disabled.")


# ==================== CONFIGURATION ====================

class Config:
    # Camera
    CAM_RESOLUTION = (160, 120)
    CAM_FPS = 15
    
    # MediaPipe
    MP_COMPLEXITY = 0
    MP_MIN_DETECTION = 0.5
    MP_MIN_TRACKING = 0.5
    
    # Features
    NUM_LANDMARKS = 21
    
    # Model
    TIER1_THRESHOLD = 500  # Use Naive Bayes
    TIER2_THRESHOLD = 2000  # Use Decision Tree
    
    # Prediction
    MIN_CONFIDENCE = 0.75
    HIGH_CONFIDENCE = 0.85
    COOLDOWN = 1.5
    SMOOTHING_WINDOW = 3
    
    # Audio
    TTS_RATE = 150
    TTS_VOLUME = 0.8
    
    # Directories
    DATA_DIR = Path("data")
    MODEL_DIR = Path("models")
    
    @classmethod
    def setup(cls):
        cls.DATA_DIR.mkdir(exist_ok=True)
        cls.MODEL_DIR.mkdir(exist_ok=True)


# ==================== FEATURE EXTRACTION ====================

class FeatureExtractor:
    """Extract features from hand landmarks"""
    
    def extract(self, landmarks):
        """Extract normalized features"""
        if landmarks is None or len(landmarks) != Config.NUM_LANDMARKS:
            return None
        
        # Normalize to wrist
        landmarks = landmarks - landmarks[0]
        
        # Calculate bbox diagonal for scaling
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        width = np.max(x_coords) - np.min(x_coords)
        height = np.max(y_coords) - np.min(y_coords)
        diagonal = np.sqrt(width**2 + height**2)
        
        if diagonal > 0:
            landmarks = landmarks / diagonal
        
        features = []
        
        # 1. Normalized landmarks (63 features)
        features.extend(landmarks.flatten())
        
        # 2. Finger tip distances from wrist (5 features)
        wrist = landmarks[0]
        tips = [4, 8, 12, 16, 20]
        for tip_idx in tips:
            dist = np.linalg.norm(landmarks[tip_idx] - wrist)
            features.append(dist)
        
        # 3. Inter-finger angles (4 features)
        for i in range(len(tips) - 1):
            v1 = landmarks[tips[i]] - wrist
            v2 = landmarks[tips[i + 1]] - wrist
            
            v1_norm = np.linalg.norm(v1)
            v2_norm = np.linalg.norm(v2)
            
            if v1_norm > 0 and v2_norm > 0:
                cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.degrees(np.arccos(cos_angle))
            else:
                angle = 0.0
            
            features.append(angle)
        
        # 4. Aspect ratio (1 feature)
        aspect_ratio = width / height if height > 0 else 1.0
        features.append(aspect_ratio)
        
        return np.array(features, dtype=np.float32)


# ==================== MODEL ====================

class GestureModel:
    """Ultra-lightweight ML model"""
    
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.scaler = MinMaxScaler()
        self.feature_selector = None
        self.metadata = {}
    
    def train(self, X, y):
        """Train model"""
        if not ML_AVAILABLE:
            raise RuntimeError("scikit-learn not available")
        
        print(f"Training with {len(X)} samples...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Feature selection
        var_threshold = VarianceThreshold(threshold=0.01)
        X_var = var_threshold.fit_transform(X_scaled)
        
        n_features = min(45, X_var.shape[1])
        selector = SelectKBest(mutual_info_classif, k=n_features)
        X_selected = selector.fit_transform(X_var, y_encoded)
        self.feature_selector = selector
        
        print(f"Features after selection: {X_selected.shape[1]}")
        
        # Select model tier
        n_samples = len(X_selected)
        if n_samples < Config.TIER1_THRESHOLD:
            self.model = GaussianNB()
            tier = "Naive Bayes"
        elif n_samples < Config.TIER2_THRESHOLD:
            self.model = DecisionTreeClassifier(max_depth=8, min_samples_split=10, random_state=42)
            tier = "Decision Tree"
        else:
            self.model = RandomForestClassifier(n_estimators=30, max_depth=6, n_jobs=2, random_state=42)
            tier = "Random Forest"
        
        print(f"Model: {tier}")
        
        # Split and train
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        start = time.time()
        self.model.fit(X_train, y_train)
        train_time = time.time() - start
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        self.metadata = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': n_samples,
            'classes': self.label_encoder.classes_.tolist(),
            'train_score': float(train_score),
            'test_score': float(test_score),
            'train_time': float(train_time)
        }
        
        print(f"Train acc: {train_score:.3f}")
        print(f"Test acc: {test_score:.3f}")
        print(f"Time: {train_time:.2f}s")
        
        return self.metadata
    
    def predict(self, X):
        """Predict gesture"""
        if self.model is None:
            raise RuntimeError("Model not trained")
        
        X = X.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        
        if self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X_scaled)
        else:
            X_selected = X_scaled
        
        y_pred = self.model.predict(X_selected)
        
        if hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba(X_selected)
            confidence = np.max(probs)
        else:
            confidence = 1.0
        
        label = self.label_encoder.inverse_transform(y_pred)[0]
        return label, float(confidence)
    
    def save(self, filename):
        """Save model"""
        if not ML_AVAILABLE:
            raise RuntimeError("joblib not available")
        
        data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'metadata': self.metadata
        }
        joblib.dump(data, filename, compress=3)
        print(f"Model saved: {filename}")
    
    def load(self, filename):
        """Load model"""
        if not ML_AVAILABLE:
            raise RuntimeError("joblib not available")
        
        data = joblib.load(filename)
        self.model = data['model']
        self.label_encoder = data['label_encoder']
        self.scaler = data['scaler']
        self.feature_selector = data.get('feature_selector')
        self.metadata = data.get('metadata', {})
        
        print(f"Model loaded: {filename}")
        print(f"Classes: {self.label_encoder.classes_}")


# ==================== SYSTEM ====================

class GestureSystem:
    """Main system"""
    
    def __init__(self):
        Config.setup()
        
        # Components
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            model_complexity=Config.MP_COMPLEXITY,
            min_detection_confidence=Config.MP_MIN_DETECTION,
            min_tracking_confidence=Config.MP_MIN_TRACKING,
            max_num_hands=1,
            static_image_mode=False
        )
        
        self.feature_extractor = FeatureExtractor()
        self.model = GestureModel() if ML_AVAILABLE else None
        
        # TTS
        self.tts = None
        if TTS_AVAILABLE:
            try:
                self.tts = pyttsx3.init()
                self.tts.setProperty('rate', Config.TTS_RATE)
                self.tts.setProperty('volume', Config.TTS_VOLUME)
            except:
                pass
        
        # State
        self.cap = None
        self.prediction_history = deque(maxlen=Config.SMOOTHING_WINDOW)
        self.last_gesture = None
        self.last_announce = 0
        self.gesture_cooldowns = {}
        
        self.frame_count = 0
        self.fps_history = deque(maxlen=30)
        self.mute = False
    
    def start_camera(self, camera_id=0):
        """Start camera"""
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("Camera failed")
        
        w, h = Config.CAM_RESOLUTION
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, Config.CAM_FPS)
    
    def detect_hand(self, frame):
        """Detect hand landmarks"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            h, w = frame.shape[:2]
            
            landmarks = np.zeros((21, 3), dtype=np.float32)
            for idx, lm in enumerate(hand.landmark):
                landmarks[idx] = [lm.x * w, lm.y * h, lm.z * w]
            
            # Calculate bbox
            x_coords = landmarks[:, 0]
            y_coords = landmarks[:, 1]
            x_min = int(max(0, np.min(x_coords)))
            y_min = int(max(0, np.min(y_coords)))
            x_max = int(min(w, np.max(x_coords)))
            y_max = int(min(h, np.max(y_coords)))
            bbox = (x_min, y_min, x_max, y_max)
            
            confidence = 1.0
            if hasattr(results, 'multi_handedness') and results.multi_handedness:
                confidence = results.multi_handedness[0].classification[0].score
            
            return landmarks, bbox, confidence
        
        return None, None, 0.0
    
    def draw_landmarks(self, frame, landmarks, bbox):
        """Draw hand visualization"""
        if landmarks is None:
            return frame
        
        # Draw bbox
        if bbox:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        # Draw connections
        connections = self.mp_hands.HAND_CONNECTIONS
        for connection in connections:
            start_idx, end_idx = connection
            start = landmarks[start_idx]
            end = landmarks[end_idx]
            cv2.line(frame,
                    (int(start[0]), int(start[1])),
                    (int(end[0]), int(end[1])),
                    (255, 255, 255), 2)
        
        # Draw landmarks
        for idx, lm in enumerate(landmarks):
            x, y = int(lm[0]), int(lm[1])
            if idx == 0:
                color = (255, 0, 0)  # Wrist: blue
            elif idx in [4, 8, 12, 16, 20]:
                color = (0, 0, 255)  # Tips: red
            else:
                color = (0, 255, 0)  # Others: green
            
            cv2.circle(frame, (x, y), 5, color, -1)
            cv2.circle(frame, (x, y), 6, (255, 255, 255), 1)
        
        return frame
    
    def announce(self, gesture, confidence, current_time):
        """Announce gesture via TTS"""
        # Check cooldown
        if gesture in self.gesture_cooldowns:
            if current_time - self.gesture_cooldowns[gesture] < Config.COOLDOWN:
                return
        
        if gesture == self.last_gesture:
            return
        
        if confidence >= Config.MIN_CONFIDENCE and not self.mute:
            if self.tts:
                try:
                    text = gesture.replace('_', ' ')
                    self.tts.say(text)
                    self.tts.runAndWait()
                except:
                    pass
            
            print(f"✋ {gesture.upper()} (conf: {confidence:.2f})")
            
            self.last_gesture = gesture
            self.gesture_cooldowns[gesture] = current_time
    
    def train_mode(self, gestures, samples_per_gesture=150):
        """Training mode"""
        print("\n" + "="*60)
        print("TRAINING MODE")
        print("="*60)
        print(f"Gestures: {', '.join(gestures)}")
        print(f"Samples per gesture: {samples_per_gesture}")
        print("\nPress SPACE to start/stop, N for next, Q to quit")
        print("="*60 + "\n")
        
        self.start_camera()
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        dataset_file = Config.DATA_DIR / f"gestures_{timestamp}.csv"
        
        all_samples = []
        current_idx = 0
        collecting = False
        collected = 0
        
        print(f"Ready: {gestures[current_idx]}")
        print("Press SPACE to start")
        
        last_time = time.time()
        
        try:
            while current_idx < len(gestures):
                ret, frame = self.cap.read()
                if not ret:
                    continue
                
                current_time = time.time()
                dt = current_time - last_time
                fps = 1.0 / dt if dt > 0 else 0
                last_time = current_time
                
                landmarks, bbox, conf = self.detect_hand(frame)
                
                # UI
                frame = self.draw_landmarks(frame, landmarks, bbox)
                
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
                cv2.putText(frame, f"Gesture: {gestures[current_idx].upper()}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.putText(frame, f"{collected}/{samples_per_gesture}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                status = "COLLECTING..." if collecting else "PAUSED"
                color = (0, 255, 0) if collecting else (0, 0, 255)
                cv2.putText(frame, status, (w-200, 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Progress bar
                bar_w = int((w - 20) * (collected / samples_per_gesture))
                cv2.rectangle(frame, (10, 70), (10 + bar_w, 75), (0, 255, 0), -1)
                cv2.rectangle(frame, (10, 70), (w - 10, 75), (255, 255, 255), 1)
                
                # FPS
                cv2.putText(frame, f"FPS: {fps:.1f}", (w-100, h-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                # Collect
                if collecting and landmarks is not None and conf >= 0.6:
                    features = self.feature_extractor.extract(landmarks)
                    
                    if features is not None:
                        sample = [gestures[current_idx]] + features.tolist()
                        all_samples.append(sample)
                        collected += 1
                        
                        print(f"Collected: {collected}/{samples_per_gesture}", end='\r')
                        
                        if collected >= samples_per_gesture:
                            print(f"\n✓ Completed: {gestures[current_idx]}")
                            current_idx += 1
                            collected = 0
                            collecting = False
                            
                            if current_idx < len(gestures):
                                print(f"\nNext: {gestures[current_idx]}")
                                print("Press SPACE to start")
                
                cv2.imshow("Training", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    collecting = not collecting
                    print("\n▶ Collecting..." if collecting else "\n⏸ Paused")
                elif key == ord('n') and not collecting:
                    current_idx += 1
                    collected = 0
                    if current_idx < len(gestures):
                        print(f"\nSkipped to: {gestures[current_idx]}")
        
        finally:
            self.cleanup()
        
        # Save and train
        if all_samples:
            print(f"\nSaving to {dataset_file}...")
            
            with open(dataset_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['label'] + [f'f{i}' for i in range(len(all_samples[0])-1)])
                writer.writerows(all_samples)
            
            print(f"✓ Saved {len(all_samples)} samples")
            
            if ML_AVAILABLE:
                print("\nTraining model...")
                X = np.array([s[1:] for s in all_samples])
                y = [s[0] for s in all_samples]
                
                self.model.train(X, y)
                
                model_file = Config.MODEL_DIR / f"model_{timestamp}.pkl"
                self.model.save(model_file)
                
                return model_file
        
        return None
    
    def infer_mode(self, model_path):
        """Inference mode"""
        if not ML_AVAILABLE:
            raise RuntimeError("ML not available")
        
        self.model.load(model_path)
        
        print("\n" + "="*60)
        print("INFERENCE MODE")
        print("="*60)
        print(f"Classes: {', '.join(self.model.label_encoder.classes_)}")
        print("\nQ: Quit | M: Mute | SPACE: Reset")
        print("="*60 + "\n")
        
        self.start_camera()
        
        last_time = time.time()
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                
                current_time = time.time()
                dt = current_time - last_time
                fps = 1.0 / dt if dt > 0 else 0
                self.fps_history.append(fps)
                last_time = current_time
                
                self.frame_count += 1
                
                landmarks, bbox, conf = self.detect_hand(frame)
                
                if landmarks is not None:
                    features = self.feature_extractor.extract(landmarks)
                    
                    if features is not None:
                        gesture, confidence = self.model.predict(features)
                        
                        self.prediction_history.append((gesture, confidence))
                        
                        if len(self.prediction_history) >= Config.SMOOTHING_WINDOW:
                            recent = [g for g, c in list(self.prediction_history)[-Config.SMOOTHING_WINDOW:]]
                            gesture = Counter(recent).most_common(1)[0][0]
                            
                            recent_conf = [c for g, c in list(self.prediction_history)[-Config.SMOOTHING_WINDOW:] if g == gesture]
                            confidence = np.mean(recent_conf)
                        
                        if confidence >= Config.MIN_CONFIDENCE:
                            self.announce(gesture, confidence, current_time)
                        
                        frame = self.draw_landmarks(frame, landmarks, bbox)
                        
                        if bbox:
                            x_min, y_min, _, _ = bbox
                            text = f"{gesture} ({confidence:.2f})"
                            cv2.putText(frame, text, (x_min, y_min - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Stats
                avg_fps = np.mean(self.fps_history) if self.fps_history else 0
                h, w = frame.shape[:2]
                
                cv2.rectangle(frame, (w-150, 0), (w, 80), (0, 0, 0), -1)
                cv2.putText(frame, f"FPS: {avg_fps:.1f}", (w-140, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                if PSUTIL_AVAILABLE:
                    cpu = psutil.cpu_percent()
                    cv2.putText(frame, f"CPU: {cpu:.0f}%", (w-140, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                if self.mute:
                    cv2.putText(frame, "MUTED", (w-140, 75),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                cv2.imshow("Gesture Recognition", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('m'):
                    self.mute = not self.mute
                    print(f"Mute: {self.mute}")
                elif key == ord(' '):
                    self.prediction_history.clear()
                    self.last_gesture = None
                    print("Reset")
                
                if self.frame_count % 100 == 0:
                    gc.collect()
        
        finally:
            self.cleanup()
    
    def test_mode(self):
        """Quick test mode"""
        print("\n🎥 Camera Test")
        print("Show your hand. Press 'q' to quit.")
        
        self.start_camera()
        
        detection_count = 0
        frame_count = 0
        start_time = time.time()
        
        try:
            while time.time() - start_time < 10:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                
                frame_count += 1
                
                landmarks, bbox, conf = self.detect_hand(frame)
                
                if landmarks is not None:
                    detection_count += 1
                    frame = self.draw_landmarks(frame, landmarks, bbox)
                
                fps = frame_count / (time.time() - start_time)
                detection_rate = (detection_count / frame_count * 100) if frame_count > 0 else 0
                
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Detection: {detection_rate:.1f}%", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow("Test", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            self.cleanup()
        
        print(f"\n✓ Test completed")
        print(f"  Frames: {frame_count}")
        print(f"  Detections: {detection_count}")
        print(f"  Avg FPS: {fps:.1f}")
        print(f"  Detection rate: {detection_rate:.1f}%")
    
    def cleanup(self):
        """Cleanup"""
        if self.cap:
            self.cap.release()
        self.hands.close()
        cv2.destroyAllWindows()


# ==================== MAIN ====================

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    
    mode = sys.argv[1].lower()
    
    system = GestureSystem()
    
    if mode == 'train':
        if len(sys.argv) < 3:
            gestures = ["thumbs_up", "peace", "fist", "open_palm", "ok_sign"]
        else:
            gestures = sys.argv[2].split(',')
        
        samples = int(sys.argv[3]) if len(sys.argv) > 3 else 150
        
        model_file = system.train_mode(gestures, samples)
        if model_file:
            print(f"\n✓ Model ready: {model_file}")
            print(f"\nRun inference:")
            print(f"  python {sys.argv[0]} infer {model_file}")
    
    elif mode == 'infer':
        if len(sys.argv) < 3:
            models = list(Config.MODEL_DIR.glob("*.pkl"))
            if not models:
                print("Error: No model found. Train first.")
                return
            model_path = max(models, key=lambda p: p.stat().st_mtime)
            print(f"Using latest: {model_path}")
        else:
            model_path = sys.argv[2]
        
        system.infer_mode(model_path)
    
    elif mode == 'test':
        system.test_mode()
    
    else:
        print(f"Unknown mode: {mode}")
        print("Use: train, infer, or test")


if __name__ == "__main__":
    main()