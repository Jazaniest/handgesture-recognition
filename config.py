"""
Gesture Recognition System - Configuration
Optimized for low-spec laptops
"""

from pathlib import Path

# ==================== PATHS ====================
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
CACHE_DIR = BASE_DIR / "cache"

# Create directories
for dir_path in [DATA_DIR, MODEL_DIR, LOGS_DIR, CACHE_DIR]:
    dir_path.mkdir(exist_ok=True)

# ==================== CAMERA SETTINGS ====================
class CameraConfig:
    # Adaptive resolution
    RESOLUTION_LOW = (160, 120)
    RESOLUTION_MED = (320, 240)
    RESOLUTION_HIGH = (640, 480)
    
    DEFAULT_RESOLUTION = RESOLUTION_HIGH
    TARGET_FPS = 15
    MAX_FPS = 15
    MIN_FPS = 8
    
    # Threading
    USE_THREADING = True
    BUFFER_SIZE = 2
    
    # Auto-upgrade threshold
    CPU_THRESHOLD_UPGRADE = 60
    CPU_THRESHOLD_DOWNGRADE = 80

# ==================== MEDIAPIPE SETTINGS ====================
class MediaPipeConfig:
    MODEL_COMPLEXITY = 0
    MIN_DETECTION_CONFIDENCE = 0.5
    MIN_TRACKING_CONFIDENCE = 0.5
    MAX_NUM_HANDS = 1
    STATIC_IMAGE_MODE = False
    
    USE_GRAYSCALE_PROCESSING = True
    SKIP_FRAME_IDLE = 2
    USE_ROI = True
    ROI_PADDING = 20

# ==================== FEATURE EXTRACTION ====================
class FeatureConfig:
    NUM_LANDMARKS = 21
    COORDS_PER_LANDMARK = 3
    
    EXTRACT_DISTANCES = True
    EXTRACT_ANGLES = True
    EXTRACT_ASPECT_RATIO = True
    
    USE_FEATURE_SELECTION = True
    MAX_FEATURES = 45
    VARIANCE_THRESHOLD = 0.01
    
    NORMALIZE_TO_WRIST = True
    SCALE_BY_BBOX = True

# ==================== DATA COLLECTION ====================
class DataConfig:
    DEFAULT_SAMPLES_PER_GESTURE = 150
    MIN_SAMPLES_PER_GESTURE = 50
    MAX_SAMPLES_PER_GESTURE = 500
    
    SIMILARITY_THRESHOLD = 0.95
    BATCH_WRITE_SIZE = 50
    MIN_DETECTION_CONFIDENCE = 0.6
    
    AUGMENT_DATA = True
    AUGMENTATION_FACTOR = 2
    FLIP_HORIZONTAL = True
    ROTATION_RANGE = 5
    NOISE_LEVEL = 0.01

# ==================== MODEL SETTINGS ====================
class ModelConfig:
    TIER1_THRESHOLD = 500
    TIER2_THRESHOLD = 2000
    
    NB_VAR_SMOOTHING = 1e-9
    
    DT_MAX_DEPTH = 8
    DT_MIN_SAMPLES_SPLIT = 10
    DT_MIN_SAMPLES_LEAF = 5
    
    RF_N_ESTIMATORS = 30
    RF_MAX_DEPTH = 6
    RF_MIN_SAMPLES_SPLIT = 10
    RF_N_JOBS = 2
    
    TEST_SIZE = 0.2
    CROSS_VAL_FOLDS = 3
    RANDOM_STATE = 42
    
    COMPRESSION_LEVEL = 3
    
    USE_PCA = False
    PCA_COMPONENTS = 20

# ==================== PREDICTION SETTINGS ====================
class PredictionConfig:
    MIN_CONFIDENCE = 0.75
    HIGH_CONFIDENCE = 0.85
    
    SMOOTHING_WINDOW = 3
    
    COOLDOWN_SECONDS = 1.5
    DETECT_GESTURE_HOLD = True
    MIN_HOLD_FRAMES = 5

# ==================== AUDIO SETTINGS ====================
class AudioConfig:
    RATE = 150
    VOLUME = 0.8
    
    USE_VOICE_CACHE = True
    CACHE_DIR = CACHE_DIR / "audio"
    
    DEFAULT_MUTE = False
    
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ==================== UI SETTINGS ====================
class UIConfig:
    WINDOW_NAME = "Hand Gesture Recognition"
    
    SHOW_SKELETON = True
    SHOW_BBOX = True
    SHOW_FPS = True
    SHOW_CPU = True
    SHOW_CONFIDENCE = True
    SHOW_HISTORY = True
    HISTORY_LENGTH = 5
    
    COLOR_GREEN = (0, 255, 0)
    COLOR_YELLOW = (0, 255, 255)
    COLOR_RED = (0, 0, 255)
    COLOR_WHITE = (255, 255, 255)
    COLOR_BLACK = (0, 0, 0)
    
    STATUS_READY = "Ready"
    STATUS_PROCESSING = "Processing"
    STATUS_ERROR = "Error"
    
    KEY_QUIT = ord('q')
    KEY_MUTE = ord('m')
    KEY_VOLUME_UP = ord('v')
    KEY_VOLUME_DOWN = ord('b')
    KEY_SILENT = ord('s')
    KEY_SPACE = ord(' ')

# ==================== PERFORMANCE SETTINGS ====================
class PerformanceConfig:
    CPU_CHECK_INTERVAL = 0.1
    MEMORY_WARNING_THRESHOLD = 70
    
    GC_INTERVAL_FRAMES = 100
    
    AUTO_THROTTLE = True
    CPU_HIGH_THRESHOLD = 80
    CPU_HIGH_DURATION = 5
    
    POWER_SAVE_MODE = True
    NO_GESTURE_TIMEOUT = 3
    POWER_SAVE_FPS = 5
    
    ENABLE_PROFILING = False
    PROFILE_OUTPUT = LOGS_DIR / "profile.txt"

# ==================== LOGGING ====================
class LogConfig:
    LEVEL = "INFO"
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    FILE = LOGS_DIR / "gesture_recognition.log"
    MAX_BYTES = 10 * 1024 * 1024
    BACKUP_COUNT = 3

# ==================== GESTURE DEFINITIONS ====================
DEFAULT_GESTURES = [
    "thumbs_up",
    "peace",
    "fist",
    "open_palm",
    "ok_sign"
]