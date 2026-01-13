"""
Hand Gesture Recognition System - ULTRA OPTIMIZED
For low-spec laptops (Intel i3 Gen 7/8, 4GB RAM, no GPU)
Target: 12-15 FPS

Usage:
    # Training mode
    python main.py --mode train --gestures "thumbs_up,peace,fist,open_palm" --samples 150
    
    # Inference mode
    python main.py --mode infer --model models/gesture_model.pkl
    
    # Benchmark mode
    python main.py --mode benchmark --duration 60
"""

import cv2
import numpy as np
import time
import argparse
import gc
import sys
from pathlib import Path
from collections import deque, Counter
import csv

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("Warning: pyttsx3 not available. Audio output disabled.")

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Warning: psutil not available. Resource monitoring limited.")

# Import modules
from config import *
from camera import CameraCapture, FrameProcessor
from detector import HandDetector, LandmarkBuffer
from features import FeatureExtractor, calculate_similarity
from model import GestureModel


class GestureRecognitionSystem:
    """Main system orchestrator"""
    
    def __init__(self, mode='infer', model_path=None, mute=False):
        self.mode = mode
        self.mute = mute
        
        # Components
        self.camera = None
        self.detector = HandDetector()
        self.frame_processor = FrameProcessor()
        self.feature_extractor = FeatureExtractor()
        self.model = GestureModel() if mode == 'infer' else None
        
        # Buffers
        self.landmark_buffer = LandmarkBuffer(buffer_size=PredictionConfig.SMOOTHING_WINDOW)
        self.prediction_history = deque(maxlen=UIConfig.HISTORY_LENGTH)
        
        # TTS Engine
        self.tts_engine = None
        if TTS_AVAILABLE and not mute:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', AudioConfig.RATE)
                self.tts_engine.setProperty('volume', AudioConfig.VOLUME)
            except:
                print("Warning: TTS initialization failed")
        
        # State
        self.last_gesture = None
        self.last_announce_time = 0
        self.gesture_cooldowns = {}
        self.frame_count = 0
        self.fps_history = deque(maxlen=30)
        self.cpu_history = deque(maxlen=30)
        self.no_gesture_start = None
        
        # Performance
        self.current_resolution = CameraConfig.DEFAULT_RESOLUTION
        self.skip_frame_counter = 0
        
        # Load model if inference mode
        if mode == 'infer' and model_path:
            self.model.load(model_path)
    
    def start_camera(self, camera_id=0):
        """Start camera capture"""
        self.camera = CameraCapture(camera_id)
        self.camera.start()
        print(f"Camera started: {self.camera.get_resolution()}")
    
    def run_inference(self):
        """Run real-time gesture recognition"""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        print("\n" + "="*60)
        print("GESTURE RECOGNITION - INFERENCE MODE")
        print("="*60)
        print(f"Classes: {', '.join(self.model.get_classes())}")
        print("\nControls:")
        print("  Q - Quit")
        print("  M - Toggle mute")
        print("  S - Toggle silent mode")
        print("  SPACE - Reset")
        print("="*60 + "\n")
        
        self.start_camera()
        
        last_time = time.time()
        
        try:
            while True:
                # Read frame
                ret, frame = self.camera.read()
                if not ret:
                    continue
                
                self.frame_count += 1
                current_time = time.time()
                
                # Calculate FPS
                dt = current_time - last_time
                if dt > 0:
                    fps = 1.0 / dt
                    self.fps_history.append(fps)
                last_time = current_time
                
                # CPU monitoring
                if PSUTIL_AVAILABLE:
                    cpu_usage = psutil.cpu_percent(interval=0)
                    self.cpu_history.append(cpu_usage)
                    avg_cpu = np.mean(self.cpu_history)
                else:
                    avg_cpu = 0
                
                # Adaptive resolution
                if self.frame_count % 100 == 0 and PSUTIL_AVAILABLE:
                    self.camera.adjust_resolution(avg_cpu)
                
                # Frame skipping for power save
                if PerformanceConfig.POWER_SAVE_MODE:
                    if self.no_gesture_start:
                        idle_time = current_time - self.no_gesture_start
                        if idle_time > PerformanceConfig.NO_GESTURE_TIMEOUT:
                            self.skip_frame_counter += 1
                            if self.skip_frame_counter % 3 != 0:
                                continue
                
                # Preprocess frame
                frame_rgb = self.frame_processor.preprocess(frame)
                
                # Detect hand
                landmarks, bbox, det_confidence = self.detector.detect(frame_rgb)
                
                # Process detection
                if landmarks is not None:
                    self.no_gesture_start = None
                    
                    # Add to buffer
                    self.landmark_buffer.add(landmarks)
                    
                    # Extract features
                    features = self.feature_extractor.extract(landmarks)
                    
                    if features is not None:
                        # Predict
                        gesture, confidence = self.model.predict(features)
                        
                        # Temporal smoothing
                        self.prediction_history.append((gesture, confidence))
                        
                        if len(self.prediction_history) >= PredictionConfig.SMOOTHING_WINDOW:
                            # Majority voting
                            recent_gestures = [g for g, c in list(self.prediction_history)[-PredictionConfig.SMOOTHING_WINDOW:]]
                            gesture_counts = Counter(recent_gestures)
                            gesture = gesture_counts.most_common(1)[0][0]
                            
                            # Average confidence
                            recent_confidences = [c for g, c in list(self.prediction_history)[-PredictionConfig.SMOOTHING_WINDOW:] if g == gesture]
                            confidence = np.mean(recent_confidences)
                        
                        # Announce if confidence high enough
                        if confidence >= PredictionConfig.MIN_CONFIDENCE:
                            self._announce_gesture(gesture, confidence, current_time)
                        
                        # Draw on frame
                        frame = self._draw_inference_ui(frame, landmarks, bbox, gesture, confidence)
                else:
                    # No hand detected
                    if self.no_gesture_start is None:
                        self.no_gesture_start = current_time
                    
                    frame = self._draw_no_detection_ui(frame)
                
                # Draw stats
                avg_fps = np.mean(self.fps_history) if self.fps_history else 0
                frame = self._draw_stats(frame, avg_fps, avg_cpu)
                
                # Show frame
                cv2.imshow(UIConfig.WINDOW_NAME, frame)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key == UIConfig.KEY_QUIT:
                    break
                elif key == UIConfig.KEY_MUTE:
                    self.mute = not self.mute
                    print(f"Mute: {self.mute}")
                elif key == UIConfig.KEY_SILENT:
                    self.mute = not self.mute
                    print(f"Silent mode: {self.mute}")
                elif key == UIConfig.KEY_SPACE:
                    self._reset_state()
                
                # Garbage collection
                if self.frame_count % PerformanceConfig.GC_INTERVAL_FRAMES == 0:
                    gc.collect()
        
        finally:
            self.cleanup()
    
    def run_training(self, gestures, samples_per_gesture=150):
        """Run training data collection"""
        print("\n" + "="*60)
        print("GESTURE RECOGNITION - TRAINING MODE")
        print("="*60)
        print(f"Gestures: {', '.join(gestures)}")
        print(f"Samples per gesture: {samples_per_gesture}")
        print("\nControls:")
        print("  SPACE - Start/Stop collection")
        print("  N - Next gesture")
        print("  Q - Quit")
        print("="*60 + "\n")
        
        self.start_camera()
        
        # Prepare dataset
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        dataset_file = DATA_DIR / f"gestures_{timestamp}.csv"
        
        all_samples = []
        current_gesture_idx = 0
        collecting = False
        samples_collected = 0
        
        print(f"\nReady to collect: {gestures[current_gesture_idx]}")
        print("Press SPACE to start collection")
        
        try:
            while current_gesture_idx < len(gestures):
                ret, frame = self.camera.read()
                if not ret:
                    continue
                
                frame_rgb = self.frame_processor.preprocess(frame)
                landmarks, bbox, confidence = self.detector.detect(frame_rgb)
                
                # Draw UI
                frame = self._draw_training_ui(
                    frame, landmarks, bbox,
                    gestures[current_gesture_idx],
                    samples_collected, samples_per_gesture,
                    collecting
                )
                
                # Collect sample
                if collecting and landmarks is not None and confidence >= DataConfig.MIN_DETECTION_CONFIDENCE:
                    features = self.feature_extractor.extract(landmarks)
                    
                    if features is not None:
                        # Check similarity with last sample
                        if all_samples:
                            last_features = all_samples[-1][1:]
                            similarity = calculate_similarity(features, last_features)
                            
                            if similarity > DataConfig.SIMILARITY_THRESHOLD:
                                continue  # Skip similar sample
                        
                        # Add sample
                        sample = [gestures[current_gesture_idx]] + features.tolist()
                        all_samples.append(sample)
                        samples_collected += 1
                        
                        print(f"Collected: {samples_collected}/{samples_per_gesture}", end='\r')
                        
                        # Check if done
                        if samples_collected >= samples_per_gesture:
                            print(f"\n✓ Completed: {gestures[current_gesture_idx]}")
                            
                            current_gesture_idx += 1
                            samples_collected = 0
                            collecting = False
                            
                            if current_gesture_idx < len(gestures):
                                print(f"\nNext gesture: {gestures[current_gesture_idx]}")
                                print("Press SPACE to start collection")
                
                cv2.imshow(UIConfig.WINDOW_NAME, frame)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key == UIConfig.KEY_QUIT:
                    break
                elif key == UIConfig.KEY_SPACE:
                    collecting = not collecting
                    if collecting:
                        print(f"\n▶ Collecting {gestures[current_gesture_idx]}...")
                    else:
                        print("\n⏸ Paused")
                elif key == ord('n') and not collecting:
                    if samples_collected > 0:
                        print(f"\nSkipping to next gesture (collected {samples_collected} samples)")
                    current_gesture_idx += 1
                    samples_collected = 0
                    if current_gesture_idx < len(gestures):
                        print(f"\nNext gesture: {gestures[current_gesture_idx]}")
        
        finally:
            self.cleanup()
        
        # Save dataset
        if all_samples:
            print(f"\nSaving dataset to {dataset_file}...")
            
            # Write CSV
            feature_names = ['label'] + self.feature_extractor.get_feature_names()
            
            with open(dataset_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(feature_names)
                writer.writerows(all_samples)
            
            print(f"✓ Saved {len(all_samples)} samples")
            
            # Train model
            print("\nTraining model...")
            X = np.array([s[1:] for s in all_samples])
            y = [s[0] for s in all_samples]
            
            model = GestureModel()
            metadata = model.train(X, y, feature_names[1:])
            
            # Save model
            model_file = model.save()
            print(f"\n✓ Model saved: {model_file}")
            print(f"✓ Accuracy: {metadata['test_score']:.3f}")
            
            return dataset_file, model_file
        
        return None, None
    
    def _announce_gesture(self, gesture, confidence, current_time):
        """Announce gesture via TTS with anti-spam"""
        # Check cooldown
        if gesture in self.gesture_cooldowns:
            if current_time - self.gesture_cooldowns[gesture] < PredictionConfig.COOLDOWN_SECONDS:
                return
        
        # Check if gesture changed
        if gesture == self.last_gesture:
            return
        
        # High confidence instant announce
        if confidence >= PredictionConfig.HIGH_CONFIDENCE or confidence >= PredictionConfig.MIN_CONFIDENCE:
            if not self.mute and self.tts_engine:
                try:
                    # Say gesture name
                    text = gesture.replace('_', ' ')
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
                except:
                    print(f"TTS error: {gesture}")
            
            # Update state
            self.last_gesture = gesture
            self.gesture_cooldowns[gesture] = current_time
            self.last_announce_time = current_time
            
            print(f"✋ {gesture.upper()} (conf: {confidence:.2f})")
    
    def _draw_inference_ui(self, frame, landmarks, bbox, gesture, confidence):
        """Draw inference UI on frame"""
        # Draw landmarks
        frame = self.detector.draw_landmarks(frame, landmarks, bbox)
        
        # Draw gesture label
        if bbox:
            x_min, y_min, x_max, y_max = bbox
            
            # Background for text
            text = f"{gesture} ({confidence:.2f})"
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x_min, y_min - text_h - 10), (x_min + text_w + 10, y_min), (0, 255, 0), -1)
            
            # Text
            cv2.putText(frame, text, (x_min + 5, y_min - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        return frame
    
    def _draw_training_ui(self, frame, landmarks, bbox, gesture, collected, target, collecting):
        """Draw training UI on frame"""
        if landmarks is not None:
            frame = self.detector.draw_landmarks(frame, landmarks, bbox)
        
        # Draw header
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
        
        # Gesture name
        cv2.putText(frame, f"Gesture: {gesture.upper()}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Progress
        progress_text = f"{collected}/{target}"
        cv2.putText(frame, progress_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Status
        status = "COLLECTING..." if collecting else "PAUSED"
        color = (0, 255, 0) if collecting else (0, 0, 255)
        cv2.putText(frame, status, (w - 200, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Progress bar
        progress_pct = collected / target
        bar_w = int((w - 20) * progress_pct)
        cv2.rectangle(frame, (10, 70), (10 + bar_w, 75), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, 70), (w - 10, 75), (255, 255, 255), 1)
        
        return frame
    
    def _draw_no_detection_ui(self, frame):
        """Draw UI when no hand detected"""
        h, w = frame.shape[:2]
        cv2.putText(frame, "No hand detected", (w//2 - 150, h//2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return frame
    
    def _draw_stats(self, frame, fps, cpu):
        """Draw performance stats"""
        h, w = frame.shape[:2]
        
        # Background
        cv2.rectangle(frame, (w - 200, 0), (w, 100), (0, 0, 0), -1)
        
        # FPS
        fps_color = (0, 255, 0) if fps >= 12 else (0, 255, 255) if fps >= 8 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 190, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2)
        
        # CPU
        if PSUTIL_AVAILABLE:
            cpu_color = (0, 255, 0) if cpu < 70 else (0, 255, 255) if cpu < 85 else (0, 0, 255)
            cv2.putText(frame, f"CPU: {cpu:.0f}%", (w - 190, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, cpu_color, 2)
        
        # Resolution
        res_text = f"{self.camera.get_resolution()[0]}x{self.camera.get_resolution()[1]}"
        cv2.putText(frame, res_text, (w - 190, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Mute status
        if self.mute:
            cv2.putText(frame, "MUTED", (w - 190, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return frame
    
    def _reset_state(self):
        """Reset system state"""
        self.prediction_history.clear()
        self.landmark_buffer.clear()
        self.last_gesture = None
        self.gesture_cooldowns.clear()
        print("State reset")
    
    def cleanup(self):
        """Cleanup resources"""
        if self.camera:
            self.camera.stop()
        self.detector.close()
        cv2.destroyAllWindows()
        print("\nCleanup completed")


def main():
    parser = argparse.ArgumentParser(description="Hand Gesture Recognition System")
    parser.add_argument('--mode', choices=['train', 'infer', 'benchmark'], default='infer',
                       help='Operation mode')
    parser.add_argument('--model', type=str, help='Model file path (for inference)')
    parser.add_argument('--gestures', type=str, help='Comma-separated gesture names (for training)')
    parser.add_argument('--samples', type=int, default=150, help='Samples per gesture (for training)')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--mute', action='store_true', help='Disable audio')
    parser.add_argument('--duration', type=int, default=60, help='Benchmark duration (seconds)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        if not args.gestures:
            gestures = DEFAULT_GESTURES
        else:
            gestures = [g.strip() for g in args.gestures.split(',')]
        
        system = GestureRecognitionSystem(mode='train')
        system.run_training(gestures, args.samples)
    
    elif args.mode == 'infer':
        if not args.model:
            # Find latest model
            models = list(MODEL_DIR.glob("*.pkl"))
            if not models:
                print("Error: No model found. Please train first or specify --model")
                return
            args.model = max(models, key=lambda p: p.stat().st_mtime)
            print(f"Using latest model: {args.model}")
        
        system = GestureRecognitionSystem(mode='infer', model_path=args.model, mute=args.mute)
        system.run_inference()
    
    elif args.mode == 'benchmark':
        print(f"Running benchmark for {args.duration} seconds...")
        # TODO: Implement benchmark mode
        print("Benchmark mode not yet implemented")


if __name__ == "__main__":
    main()