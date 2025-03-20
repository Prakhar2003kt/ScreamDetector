import numpy as np
import librosa
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import logging
import os

logger = logging.getLogger(__name__)

class ScreamDetectionModel:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False

    def create_model(self, input_shape):
        """Create the neural network model"""
        model = models.Sequential()
        model.add(layers.Dense(256, activation='relu', input_shape=(input_shape,)))
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(128, activation='relu'))
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(2, activation='softmax'))

        model.compile(optimizer='adam', 
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
        return model

    def predict(self, features):
        """
        Predict if audio contains a scream
        Returns: (prediction, confidence)
        """
        try:
            if not self.is_trained:
                raise ValueError("Model not trained")

            prediction = self.model.predict(features)
            confidence = np.max(prediction)
            predicted_label = np.argmax(prediction)
            return bool(predicted_label == 1), float(confidence)

        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            logger.exception("Detailed prediction error:")
            raise

    def save_model(self):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        try:
            self.model.save("scream_detection_model.keras")
            logger.info("Model saved successfully")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    def load_model(self):
        """Load a trained model"""
        try:
            self.model = models.load_model("scream_detection_model.keras")
            self.is_trained = True
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

# Initialize global model instance
model = ScreamDetectionModel()

def train_model(features, labels):
    """Train the global model instance"""
    try:
        logger.info(f"Starting training with {len(features)} samples...")

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42
        )

        # Create and train model
        input_shape = X_train.shape[1]
        model.model = model.create_model(input_shape)

        history = model.model.fit(
            X_train, y_train,
            epochs=150,
            batch_size=32,
            validation_data=(X_test, y_test)
        )

        # Evaluate model
        loss, accuracy = model.model.evaluate(X_test, y_test)
        logger.info(f"Test accuracy: {accuracy:.4f}")
        model.is_trained = True

        # Save the trained model
        model.save_model()
        return True

    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        logger.exception("Detailed training error:")
        return False

def predict_scream(features):
    """Make prediction using the global model instance"""
    return model.predict(features)