"""
Optimized MediaPipe hand detector
"""

import cv2
import mediapipe as mp
import numpy as np
from config import MediaPipeConfig


class HandDetector:
    """Optimized MediaPipe hand landmark detector"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize detector with optimal settings
        self.hands = self.mp_hands.Hands(
            model_complexity=MediaPipeConfig.MODEL_COMPLEXITY,
            min_detection_confidence=MediaPipeConfig.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MediaPipeConfig.MIN_TRACKING_CONFIDENCE,
            max_num_hands=MediaPipeConfig.MAX_NUM_HANDS,
            static_image_mode=MediaPipeConfig.STATIC_IMAGE_MODE
        )
        
        # Cache
        self.last_landmarks = None
        self.last_bbox = None
        self.detection_count = 0
        
    def detect(self, frame):
        """
        Detect hand landmarks in frame
        Returns: (landmarks, bbox, confidence)
        """
        if frame is None:
            return None, None, 0.0

        # JANGAN FLIP - Biarkan MediaPipe process frame asli
        # frame_flipped = cv2.flip(frame, 1)  # ❌ HAPUS INI
        
        # Process with MediaPipe langsung dengan frame asli
        results = self.hands.process(frame)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract landmark coordinates
            landmarks = self._extract_landmarks(hand_landmarks, frame.shape)
            
            # Calculate bounding box
            bbox = self._calculate_bbox(landmarks, frame.shape)
            
            # JANGAN flip balik - langsung return
            # landmarks = self._flip_landmarks_back(landmarks, frame.shape[1])  # ❌ HAPUS
            # bbox = self._flip_bbox_back(bbox, frame.shape[1])  # ❌ HAPUS
            
            confidence = 1.0
            if hasattr(results, 'multi_handedness') and results.multi_handedness:
                confidence = results.multi_handedness[0].classification[0].score
            
            self.last_landmarks = landmarks
            self.last_bbox = bbox
            self.detection_count += 1
            
            return landmarks, bbox, confidence
        
        return None, None, 0.0
    
    def _flip_landmarks_back(self, landmarks, frame_width):
        """Flip landmarks back to original orientation"""
        if landmarks is None:
            return None
        
        flipped = landmarks.copy()
        flipped[:, 0] = frame_width - flipped[:, 0]  # Flip X coordinate
        return flipped

    def _flip_bbox_back(self, bbox, frame_width):
        """Flip bounding box back to original orientation"""
        if bbox is None:
            return None
        
        x_min, y_min, x_max, y_max = bbox
        new_x_min = frame_width - x_max
        new_x_max = frame_width - x_min
        return (new_x_min, y_min, new_x_max, y_max)

    def _extract_landmarks(self, hand_landmarks, frame_shape):
        """Extract landmark coordinates as numpy array"""
        h, w = frame_shape[:2]
        landmarks = np.zeros((21, 3), dtype=np.float32)
        
        for idx, landmark in enumerate(hand_landmarks.landmark):
            landmarks[idx] = [
                landmark.x * w,
                landmark.y * h,
                landmark.z * w  # z is relative to wrist depth
            ]
        
        return landmarks
    
    def _calculate_bbox(self, landmarks, frame_shape):
        """Calculate bounding box from landmarks"""
        if landmarks is None:
            return None
        
        h, w = frame_shape[:2]
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        x_min = int(max(0, np.min(x_coords)))
        y_min = int(max(0, np.min(y_coords)))
        x_max = int(min(w, np.max(x_coords)))
        y_max = int(min(h, np.max(y_coords)))
        
        return (x_min, y_min, x_max, y_max)
    
    def draw_landmarks(self, frame, landmarks, bbox=None):
        """Draw hand landmarks and bounding box on frame"""
        if frame is None:
            return frame
        
        output = frame.copy()
        
        # Draw bounding box
        if bbox is not None:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(output, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        # Draw landmarks
        if landmarks is not None:
            # Convert landmarks to MediaPipe format for drawing
            h, w = frame.shape[:2]
            
            # Draw connections
            connections = self.mp_hands.HAND_CONNECTIONS
            for connection in connections:
                start_idx, end_idx = connection
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                
                cv2.line(output,
                        (int(start[0]), int(start[1])),
                        (int(end[0]), int(end[1])),
                        (255, 255, 255), 2)
            
            # Draw landmarks as circles
            for idx, landmark in enumerate(landmarks):
                x, y = int(landmark[0]), int(landmark[1])
                
                # Color code by finger
                if idx in [0]:  # Wrist
                    color = (255, 0, 0)  # Blue
                elif idx in [4, 8, 12, 16, 20]:  # Finger tips
                    color = (0, 0, 255)  # Red
                else:
                    color = (0, 255, 0)  # Green
                
                cv2.circle(output, (x, y), 5, color, -1)
                cv2.circle(output, (x, y), 6, (255, 255, 255), 1)
        
        return output
    
    def get_detection_stats(self):
        """Get detection statistics"""
        return {
            'total_detections': self.detection_count,
            'has_cached_landmarks': self.last_landmarks is not None
        }
    
    def reset_cache(self):
        """Reset cached results"""
        self.last_landmarks = None
        self.last_bbox = None
    
    def close(self):
        """Close MediaPipe resources"""
        if self.hands:
            self.hands.close()
    
    def __del__(self):
        self.close()


class LandmarkBuffer:
    """Buffer for temporal smoothing of landmarks"""
    
    def __init__(self, buffer_size=3):
        self.buffer_size = buffer_size
        self.buffer = []
    
    def add(self, landmarks):
        """Add landmarks to buffer"""
        if landmarks is not None:
            self.buffer.append(landmarks)
            if len(self.buffer) > self.buffer_size:
                self.buffer.pop(0)
    
    def get_smoothed(self):
        """Get temporally smoothed landmarks"""
        if not self.buffer:
            return None
        
        # Average landmarks across buffer
        return np.mean(self.buffer, axis=0)
    
    def clear(self):
        """Clear buffer"""
        self.buffer.clear()
    
    def is_full(self):
        """Check if buffer is full"""
        return len(self.buffer) >= self.buffer_size


# ==================== UTILITY FUNCTIONS ====================

def test_detector(camera_id=0):
    """Test hand detector with live camera"""
    import time
    from camera import CameraCapture
    
    print("Testing hand detector...")
    print("Press 'q' to quit")
    
    cam = CameraCapture(camera_id)
    cam.start()
    
    detector = HandDetector()
    buffer = LandmarkBuffer(buffer_size=3)
    
    frame_count = 0
    detection_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                continue
            
            frame_count += 1
            
            # Detect landmarks
            landmarks, bbox, confidence = detector.detect(frame)
            
            if landmarks is not None:
                detection_count += 1
                buffer.add(landmarks)
                
                # Draw on frame
                frame = detector.draw_landmarks(frame, landmarks, bbox)
                
                # Display confidence
                cv2.putText(frame, f"Conf: {confidence:.2f}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (0, 255, 0), 2)
            
            # Display FPS
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(frame, f"FPS: {fps:.1f}",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 0), 2)
            
            cv2.imshow("Hand Detector Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        cam.stop()
        detector.close()
        cv2.destroyAllWindows()
        
        print(f"\nStatistics:")
        print(f"Total frames: {frame_count}")
        print(f"Detections: {detection_count}")
        print(f"Detection rate: {detection_count/frame_count*100:.1f}%")
        print(f"Average FPS: {frame_count/elapsed:.1f}")


if __name__ == "__main__":
    test_detector()