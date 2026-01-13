"""
Ultra-lightweight ML model for gesture recognition
"""

import numpy as np
import joblib
from pathlib import Path
import time
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif, VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from config import ModelConfig, MODEL_DIR


class GestureModel:
    """Optimized gesture recognition model"""
    
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        self.scaler = MinMaxScaler()
        self.pca = None
        
        self.model_tier = None
        self.feature_names = []
        self.metadata = {}
        
    def train(self, X, y, feature_names=None):
        """
        Train model on features and labels
        X: feature matrix (n_samples, n_features)
        y: labels (n_samples,)
        """
        print(f"Training model with {len(X)} samples...")
        
        # Store feature names
        if feature_names:
            self.feature_names = feature_names
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Scale features to [0, 1] for better performance
        X_scaled = self.scaler.fit_transform(X)
        
        # Feature selection
        X_selected = self._select_features(X_scaled, y_encoded)
        
        # Select model tier based on data size
        n_samples = len(X_selected)
        self.model_tier = self._select_model_tier(n_samples)
        
        print(f"Selected model tier: {self.model_tier}")
        print(f"Features after selection: {X_selected.shape[1]}")
        
        # Train model
        self.model = self._create_model(self.model_tier)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y_encoded,
            test_size=ModelConfig.TEST_SIZE,
            random_state=ModelConfig.RANDOM_STATE,
            stratify=y_encoded
        )
        
        # Train
        start_time = time.time()
        self.model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_selected, y_encoded,
            cv=ModelConfig.CROSS_VAL_FOLDS,
            n_jobs=1
        )
        
        # Store metadata
        self.metadata = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': n_samples,
            'n_features': X_selected.shape[1],
            'n_classes': len(np.unique(y)),
            'classes': self.label_encoder.classes_.tolist(),
            'model_tier': self.model_tier,
            'train_score': float(train_score),
            'test_score': float(test_score),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'train_time': float(train_time)
        }
        
        print(f"\nTraining Results:")
        print(f"  Train accuracy: {train_score:.3f}")
        print(f"  Test accuracy: {test_score:.3f}")
        print(f"  CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
        print(f"  Training time: {train_time:.2f}s")
        
        return self.metadata
    
    def _select_model_tier(self, n_samples):
        """Select model tier based on data size"""
        if n_samples < ModelConfig.TIER1_THRESHOLD:
            return 'tier1'  # Naive Bayes
        elif n_samples < ModelConfig.TIER2_THRESHOLD:
            return 'tier2'  # Decision Tree
        else:
            return 'tier3'  # Random Forest
    
    def _create_model(self, tier):
        """Create model based on tier"""
        if tier == 'tier1':
            return GaussianNB(var_smoothing=ModelConfig.NB_VAR_SMOOTHING)
        elif tier == 'tier2':
            return DecisionTreeClassifier(
                max_depth=ModelConfig.DT_MAX_DEPTH,
                min_samples_split=ModelConfig.DT_MIN_SAMPLES_SPLIT,
                min_samples_leaf=ModelConfig.DT_MIN_SAMPLES_LEAF,
                random_state=ModelConfig.RANDOM_STATE
            )
        else:  # tier3
            return RandomForestClassifier(
                n_estimators=ModelConfig.RF_N_ESTIMATORS,
                max_depth=ModelConfig.RF_MAX_DEPTH,
                min_samples_split=ModelConfig.RF_MIN_SAMPLES_SPLIT,
                n_jobs=ModelConfig.RF_N_JOBS,
                random_state=ModelConfig.RANDOM_STATE
            )
    
    def _select_features(self, X, y):
        """Apply feature selection"""
        if not FeatureConfig.USE_FEATURE_SELECTION:
            return X
        
        # Variance threshold
        var_threshold = VarianceThreshold(threshold=FeatureConfig.VARIANCE_THRESHOLD)
        X_var = var_threshold.fit_transform(X)
        
        print(f"After variance threshold: {X_var.shape[1]} features")
        
        # SelectKBest
        n_features = min(FeatureConfig.MAX_FEATURES, X_var.shape[1])
        
        try:
            selector = SelectKBest(mutual_info_classif, k=n_features)
            X_selected = selector.fit_transform(X_var, y)
            self.feature_selector = selector
            
            print(f"After SelectKBest: {X_selected.shape[1]} features")
            
        except Exception as e:
            print(f"Feature selection failed: {e}, using all features")
            X_selected = X_var
            self.feature_selector = None
        
        return X_selected
    
    def predict(self, X):
        """
        Predict gesture from features
        Returns: (label, confidence)
        """
        if self.model is None:
            raise RuntimeError("Model not trained")
        
        # Ensure X is 2D
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        # Scale
        X_scaled = self.scaler.transform(X)
        
        # Select features
        if self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X_scaled)
        else:
            X_selected = X_scaled
        
        # Predict
        y_pred = self.model.predict(X_selected)
        
        # Get probabilities
        if hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba(X_selected)
            confidence = np.max(probs)
        else:
            confidence = 1.0  # No probability support
        
        # Decode label
        label = self.label_encoder.inverse_transform(y_pred)[0]
        
        return label, float(confidence)
    
    def predict_proba(self, X):
        """Get prediction probabilities for all classes"""
        if self.model is None or not hasattr(self.model, 'predict_proba'):
            return None
        
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        X_scaled = self.scaler.transform(X)
        
        if self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X_scaled)
        else:
            X_selected = X_scaled
        
        probs = self.model.predict_proba(X_selected)[0]
        
        # Return dict of class: probability
        return {
            self.label_encoder.classes_[i]: float(probs[i])
            for i in range(len(probs))
        }
    
    def save(self, filename=None):
        """Save model to file"""
        if self.model is None:
            raise RuntimeError("No model to save")
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = MODEL_DIR / f"gesture_model_{timestamp}.pkl"
        else:
            filename = Path(filename)
        
        # Prepare data
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_selector': self.feature_selector,
            'scaler': self.scaler,
            'pca': self.pca,
            'model_tier': self.model_tier,
            'feature_names': self.feature_names,
            'metadata': self.metadata
        }
        
        # Save with compression
        joblib.dump(model_data, filename, compress=ModelConfig.COMPRESSION_LEVEL)
        
        print(f"Model saved to: {filename}")
        return filename
    
    def load(self, filename):
        """Load model from file"""
        filename = Path(filename)
        
        if not filename.exists():
            raise FileNotFoundError(f"Model file not found: {filename}")
        
        # Load
        model_data = joblib.load(filename)
        
        # Restore
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.feature_selector = model_data.get('feature_selector')
        self.scaler = model_data.get('scaler', MinMaxScaler())
        self.pca = model_data.get('pca')
        self.model_tier = model_data.get('model_tier', 'unknown')
        self.feature_names = model_data.get('feature_names', [])
        self.metadata = model_data.get('metadata', {})
        
        print(f"Model loaded from: {filename}")
        print(f"Classes: {self.label_encoder.classes_}")
        print(f"Metadata: {self.metadata}")
        
        return self.metadata
    
    def get_classes(self):
        """Get list of gesture classes"""
        return self.label_encoder.classes_.tolist()


# Import here to avoid circular dependency
from config import FeatureConfig


# ==================== TESTING ====================

def test_model():
    """Test model with dummy data"""
    print("Testing gesture model...")
    
    # Create dummy data
    n_samples = 1000
    n_features = 73
    n_classes = 5
    
    X = np.random.rand(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)
    
    # Create labels
    labels = [f"gesture_{i}" for i in range(n_classes)]
    y_labels = [labels[i] for i in y]
    
    # Train model
    model = GestureModel()
    metadata = model.train(X, y_labels)
    
    # Test prediction
    test_sample = X[0]
    label, confidence = model.predict(test_sample)
    print(f"\nTest prediction: {label} (confidence: {confidence:.3f})")
    
    # Test probabilities
    probs = model.predict_proba(test_sample)
    print(f"All probabilities: {probs}")
    
    # Save and load
    model_file = MODEL_DIR / "test_model.pkl"
    model.save(model_file)
    
    # Load
    model2 = GestureModel()
    model2.load(model_file)
    
    # Test loaded model
    label2, confidence2 = model2.predict(test_sample)
    print(f"Loaded model prediction: {label2} (confidence: {confidence2:.3f})")
    
    # Cleanup
    model_file.unlink()
    print("\nTest completed successfully!")


if __name__ == "__main__":
    test_model()