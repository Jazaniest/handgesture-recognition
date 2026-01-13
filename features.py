"""
Efficient feature extraction and engineering
"""

import numpy as np
from config import FeatureConfig


class FeatureExtractor:
    """Extract and engineer features from hand landmarks"""
    
    def __init__(self):
        self.feature_names = []
        self._build_feature_names()
    
    def _build_feature_names(self):
        """Build feature name list"""
        # Normalized landmarks (x, y, z for 21 points)
        for i in range(FeatureConfig.NUM_LANDMARKS):
            self.feature_names.extend([
                f'landmark_{i}_x',
                f'landmark_{i}_y',
                f'landmark_{i}_z'
            ])
        
        if FeatureConfig.EXTRACT_DISTANCES:
            # Finger tip distances (5 distances)
            tips = ['thumb', 'index', 'middle', 'ring', 'pinky']
            for tip in tips:
                self.feature_names.append(f'dist_{tip}_tip')
        
        if FeatureConfig.EXTRACT_ANGLES:
            # Inter-finger angles (4 angles)
            angles = ['thumb_index', 'index_middle', 'middle_ring', 'ring_pinky']
            for angle in angles:
                self.feature_names.append(f'angle_{angle}')
        
        if FeatureConfig.EXTRACT_ASPECT_RATIO:
            self.feature_names.append('aspect_ratio')
    
    def extract(self, landmarks):
        """
        Extract all features from landmarks
        Returns: feature vector (numpy array)
        """
        if landmarks is None or len(landmarks) != FeatureConfig.NUM_LANDMARKS:
            return None
        
        features = []
        
        # Step 1: Normalize landmarks
        normalized = self._normalize_landmarks(landmarks)
        features.extend(normalized.flatten())
        
        # Step 2: Extract finger tip distances
        if FeatureConfig.EXTRACT_DISTANCES:
            distances = self._extract_distances(normalized)
            features.extend(distances)
        
        # Step 3: Extract angles
        if FeatureConfig.EXTRACT_ANGLES:
            angles = self._extract_angles(normalized)
            features.extend(angles)
        
        # Step 4: Extract aspect ratio
        if FeatureConfig.EXTRACT_ASPECT_RATIO:
            aspect_ratio = self._extract_aspect_ratio(normalized)
            features.append(aspect_ratio)
        
        return np.array(features, dtype=np.float32)
    
    def _normalize_landmarks(self, landmarks):
        """
        Normalize landmarks:
        1. Center to wrist (landmark 0)
        2. Scale by bounding box diagonal
        """
        landmarks = landmarks.copy()
        
        if FeatureConfig.NORMALIZE_TO_WRIST:
            # Center to wrist
            wrist = landmarks[0]
            landmarks = landmarks - wrist
        
        if FeatureConfig.SCALE_BY_BBOX:
            # Calculate bbox diagonal
            x_coords = landmarks[:, 0]
            y_coords = landmarks[:, 1]
            
            width = np.max(x_coords) - np.min(x_coords)
            height = np.max(y_coords) - np.min(y_coords)
            diagonal = np.sqrt(width**2 + height**2)
            
            if diagonal > 0:
                landmarks = landmarks / diagonal
        
        return landmarks
    
    def _extract_distances(self, landmarks):
        """
        Extract distances from wrist to finger tips
        Finger tips: 4, 8, 12, 16, 20
        """
        wrist = landmarks[0]
        tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        
        distances = []
        for tip_idx in tips:
            tip = landmarks[tip_idx]
            dist = np.linalg.norm(tip - wrist)
            distances.append(dist)
        
        return distances
    
    def _extract_angles(self, landmarks):
        """
        Extract angles between consecutive fingers
        """
        wrist = landmarks[0]
        tips = [4, 8, 12, 16, 20]  # Finger tips
        
        angles = []
        for i in range(len(tips) - 1):
            # Vectors from wrist to finger tips
            v1 = landmarks[tips[i]] - wrist
            v2 = landmarks[tips[i + 1]] - wrist
            
            # Calculate angle
            angle = self._angle_between_vectors(v1, v2)
            angles.append(angle)
        
        return angles
    
    def _angle_between_vectors(self, v1, v2):
        """Calculate angle between two vectors in degrees"""
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)
        
        if v1_norm == 0 or v2_norm == 0:
            return 0.0
        
        cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def _extract_aspect_ratio(self, landmarks):
        """Extract hand aspect ratio (width/height)"""
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        width = np.max(x_coords) - np.min(x_coords)
        height = np.max(y_coords) - np.min(y_coords)
        
        if height > 0:
            return width / height
        return 1.0
    
    def get_feature_names(self):
        """Get list of feature names"""
        return self.feature_names
    
    def get_feature_count(self):
        """Get total number of features"""
        return len(self.feature_names)


class FeatureNormalizer:
    """Normalize features for model training"""
    
    def __init__(self):
        self.mean = None
        self.std = None
        self.fitted = False
    
    def fit(self, features):
        """Fit normalizer on training data"""
        features = np.array(features)
        self.mean = np.mean(features, axis=0)
        self.std = np.std(features, axis=0)
        
        # Avoid division by zero
        self.std[self.std == 0] = 1.0
        
        self.fitted = True
    
    def transform(self, features):
        """Transform features using fitted parameters"""
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted")
        
        features = np.array(features)
        return (features - self.mean) / self.std
    
    def fit_transform(self, features):
        """Fit and transform in one step"""
        self.fit(features)
        return self.transform(features)
    
    def inverse_transform(self, features):
        """Inverse transform (denormalize)"""
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted")
        
        features = np.array(features)
        return features * self.std + self.mean


class FeatureAugmenter:
    """Augment features for data expansion"""
    
    def __init__(self):
        self.feature_extractor = FeatureExtractor()
    
    def augment_landmarks(self, landmarks):
        """
        Augment landmarks with transformations
        Returns: list of augmented landmark arrays
        """
        augmented = [landmarks]  # Include original
        
        # Horizontal flip
        if True:  # Always apply
            flipped = self._flip_horizontal(landmarks)
            augmented.append(flipped)
        
        # Small rotations
        for angle in [-5, 5]:  # ±5 degrees
            rotated = self._rotate_z(landmarks, angle)
            augmented.append(rotated)
        
        # Add noise
        noisy = self._add_noise(landmarks, noise_level=0.01)
        augmented.append(noisy)
        
        return augmented
    
    def _flip_horizontal(self, landmarks):
        """Flip landmarks horizontally"""
        flipped = landmarks.copy()
        flipped[:, 0] = -flipped[:, 0]  # Flip x coordinates
        return flipped
    
    def _rotate_z(self, landmarks, angle_degrees):
        """Rotate landmarks around z-axis"""
        angle = np.radians(angle_degrees)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
        
        rotated = landmarks @ rotation_matrix.T
        return rotated
    
    def _add_noise(self, landmarks, noise_level=0.01):
        """Add Gaussian noise to landmarks"""
        noise = np.random.normal(0, noise_level, landmarks.shape)
        return landmarks + noise


def calculate_similarity(features1, features2):
    """Calculate cosine similarity between two feature vectors"""
    if features1 is None or features2 is None:
        return 0.0
    
    features1 = np.array(features1).flatten()
    features2 = np.array(features2).flatten()
    
    norm1 = np.linalg.norm(features1)
    norm2 = np.linalg.norm(features2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    similarity = np.dot(features1, features2) / (norm1 * norm2)
    return float(similarity)


# ==================== TESTING ====================

def test_feature_extraction():
    """Test feature extraction with dummy data"""
    print("Testing feature extraction...")
    
    # Create dummy landmarks (21 points, 3 coords each)
    landmarks = np.random.rand(21, 3) * 100
    
    extractor = FeatureExtractor()
    features = extractor.extract(landmarks)
    
    print(f"Input landmarks shape: {landmarks.shape}")
    print(f"Extracted features shape: {features.shape}")
    print(f"Feature count: {extractor.get_feature_count()}")
    print(f"Feature names (first 10): {extractor.get_feature_names()[:10]}")
    
    # Test augmentation
    print("\nTesting augmentation...")
    augmenter = FeatureAugmenter()
    augmented = augmenter.augment_landmarks(landmarks)
    print(f"Generated {len(augmented)} augmented samples")
    
    # Test similarity
    features1 = extractor.extract(landmarks)
    features2 = extractor.extract(augmented[0])
    similarity = calculate_similarity(features1, features2)
    print(f"Similarity between original and augmented: {similarity:.3f}")


if __name__ == "__main__":
    test_feature_extraction()