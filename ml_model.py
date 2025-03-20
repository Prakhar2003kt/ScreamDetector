import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import logging

logger = logging.getLogger(__name__)

class ScreamDetectionModel:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1  # Use all available cores
        )
        self.is_trained = False

    def train(self, X, y):
        """
        Train the model with audio features and labels
        X: Array of audio features (n_samples, n_features)
        y: Array of labels (0 for non-scream, 1 for scream)
        """
        try:
            logger.info(f"Starting model training with {len(X)} samples")

            # Split dataset
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            logger.info(f"Train set size: {len(X_train)}, Test set size: {len(X_test)}")

            # Train model
            self.model.fit(X_train, y_train)

            # Evaluate model
            train_score = self.model.score(X_train, y_train)
            test_score = self.model.score(X_test, y_test)

            y_pred = self.model.predict(X_test)
            report = classification_report(y_test, y_pred)

            logger.info(f"Training Score: {train_score:.4f}")
            logger.info(f"Test Score: {test_score:.4f}")
            logger.info("Classification Report:\n" + report)

            self.is_trained = True
            return True

        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            logger.exception("Detailed training error:")
            return False

    def save_model(self, filepath):
        """Save the trained model to disk"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        try:
            joblib.dump(self.model, filepath)
            logger.info(f"Model saved successfully to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model to {filepath}: {str(e)}")
            raise

    def load_model(self, filepath):
        """Load a trained model from disk"""
        try:
            self.model = joblib.load(filepath)
            self.is_trained = True
            logger.info(f"Model loaded successfully from {filepath}")
        except Exception as e:
            logger.error(f"Error loading model from {filepath}: {str(e)}")
            raise

    def predict(self, features):
        """
        Predict if audio contains a scream
        Returns: (prediction, confidence)
        """
        try:
            if not self.is_trained:
                raise ValueError("Model not trained")

            # Log input shape for debugging
            logger.debug(f"Input features shape: {features.shape}")

            # Make prediction
            prediction = self.model.predict(features)
            proba = self.model.predict_proba(features)

            # Get the highest probability as confidence
            confidence = np.max(proba)  # This returns a scalar

            logger.debug(f"Prediction: {prediction[0]}, Confidence: {confidence:.4f}")

            return bool(prediction[0]), confidence  # Fixed: Return confidence directly

        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            logger.exception("Detailed prediction error:")
            raise

# Initialize global model instance
model = ScreamDetectionModel()

def train_model(features, labels):
    """
    Train the global model instance
    Returns: True if training successful, False otherwise
    """
    return model.train(features, labels)

def predict_scream(features):
    """
    Make prediction using the global model instance
    Returns: (prediction, confidence)
    """
    return model.predict(features)