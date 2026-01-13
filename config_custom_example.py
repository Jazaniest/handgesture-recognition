# Custom Configuration
# Copy this file to config_custom.py and modify as needed

from config import *

# Example: Lower resolution for even better performance
CameraConfig.DEFAULT_RESOLUTION = (160, 120)
CameraConfig.TARGET_FPS = 12

# Example: Disable some features for speed
FeatureConfig.EXTRACT_ANGLES = False
UIConfig.SHOW_CPU = False

# Example: Adjust confidence thresholds
PredictionConfig.MIN_CONFIDENCE = 0.70
PredictionConfig.HIGH_CONFIDENCE = 0.80
