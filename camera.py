"""
Thread-safe camera capture with adaptive resolution
"""

import cv2
import threading
import time
from queue import Queue
import numpy as np
from config import CameraConfig, PerformanceConfig


class CameraCapture:
    """Thread-safe camera capture with adaptive resolution"""
    
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        self.cap = None
        self.frame_queue = Queue(maxsize=CameraConfig.BUFFER_SIZE)
        self.thread = None
        self.running = False
        
        # Current settings
        self.current_resolution = CameraConfig.DEFAULT_RESOLUTION
        self.current_fps = CameraConfig.TARGET_FPS
        
        # Stats
        self.frames_captured = 0
        self.last_fps_time = time.time()
        self.actual_fps = 0
        
    def start(self):
        """Start camera capture thread"""
        if self.running:
            return
        
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        # Set initial resolution
        self._set_resolution(self.current_resolution)
        
        # Set FPS if supported
        self.cap.set(cv2.CAP_PROP_FPS, self.current_fps)
        
        self.running = True
        if CameraConfig.USE_THREADING:
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
    
    def _set_resolution(self, resolution):
        """Set camera resolution"""
        width, height = resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.current_resolution = resolution
    
    def _capture_loop(self):
        """Background capture loop"""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Clear old frames if queue is full
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                
                self.frame_queue.put(frame)
                self.frames_captured += 1
                
                # Calculate FPS
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    self.actual_fps = self.frames_captured
                    self.frames_captured = 0
                    self.last_fps_time = current_time
            else:
                time.sleep(0.001)
    
    def read(self):
        """Read frame from queue or directly from camera"""
        if CameraConfig.USE_THREADING:
            if not self.frame_queue.empty():
                return True, self.frame_queue.get()
            else:
                return False, None
        else:
            ret, frame = self.cap.read()
            if ret:
                self.frames_captured += 1
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    self.actual_fps = self.frames_captured
                    self.frames_captured = 0
                    self.last_fps_time = current_time
            return ret, frame
    
    def adjust_resolution(self, cpu_usage):
        """Adaptively adjust resolution based on CPU usage"""
        if cpu_usage < CameraConfig.CPU_THRESHOLD_UPGRADE:
            # Upgrade resolution if possible
            if self.current_resolution == CameraConfig.RESOLUTION_LOW:
                self._set_resolution(CameraConfig.RESOLUTION_MED)
                return "upgraded"
        elif cpu_usage > CameraConfig.CPU_THRESHOLD_DOWNGRADE:
            # Downgrade resolution
            if self.current_resolution == CameraConfig.RESOLUTION_MED:
                self._set_resolution(CameraConfig.RESOLUTION_LOW)
                return "downgraded"
        return "unchanged"
    
    def get_fps(self):
        """Get actual FPS"""
        return self.actual_fps
    
    def get_resolution(self):
        """Get current resolution"""
        return self.current_resolution
    
    def stop(self):
        """Stop camera capture"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
    
    def __del__(self):
        self.stop()


class FrameProcessor:
    """Efficient frame preprocessing"""
    
    def __init__(self):
        self.last_roi = None
        self.frame_count = 0
        
    def preprocess(self, frame, use_grayscale=True):
        """Preprocess frame for MediaPipe"""
        if frame is None:
            return None
        
        # Convert to RGB (MediaPipe requires RGB)
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame
        
        return frame_rgb
    
    def apply_roi(self, frame, bbox, padding=20):
        """Apply Region of Interest cropping"""
        if frame is None or bbox is None:
            return frame, None
        
        h, w = frame.shape[:2]
        x_min, y_min, x_max, y_max = bbox
        
        # Add padding
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        roi = frame[y_min:y_max, x_min:x_max]
        roi_coords = (x_min, y_min, x_max, y_max)
        
        self.last_roi = roi_coords
        return roi, roi_coords
    
    def should_skip_frame(self, skip_rate=2):
        """Determine if frame should be skipped"""
        self.frame_count += 1
        return (self.frame_count % skip_rate) != 0
    
    def resize_for_processing(self, frame, target_size=(320, 240)):
        """Resize frame to target size"""
        if frame is None:
            return None
        return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)


# ==================== UTILITY FUNCTIONS ====================

def test_camera(camera_id=0, duration=5):
    """Test camera capture for specified duration"""
    print(f"Testing camera {camera_id} for {duration} seconds...")
    
    cam = CameraCapture(camera_id)
    cam.start()
    
    start_time = time.time()
    frame_count = 0
    
    try:
        while time.time() - start_time < duration:
            ret, frame = cam.read()
            if ret:
                frame_count += 1
                cv2.imshow("Camera Test", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            time.sleep(0.01)
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed
    
    print(f"Captured {frame_count} frames in {elapsed:.2f} seconds")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Resolution: {cam.get_resolution()}")


if __name__ == "__main__":
    test_camera()