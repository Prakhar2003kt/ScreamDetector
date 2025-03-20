import numpy as np
import logging
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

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

    def train(self, X, y):
        """
        Train the model with audio features and labels
        X: Array of audio features
        y: Array of labels (0 for non-scream, 1 for scream)
        """
        try:
            logger.info(f"Starting model training with {len(X)} samples")

            # Encode labels
            y_encoded = self.label_encoder.fit_transform(y)
            y_categorical = to_categorical(y_encoded)

            # Split dataset
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_categorical, test_size=0.2, random_state=42
            )

            # Create and train model
            input_shape = X_train.shape[1]
            self.model = self.create_model(input_shape)

            history = self.model.fit(
                X_train, y_train,
                epochs=150,
                batch_size=32,
                validation_data=(X_test, y_test)
            )

            # Evaluate model
            loss, accuracy = self.model.evaluate(X_test, y_test)
            logger.info(f"Test accuracy: {accuracy:.4f}")
            logger.info(f"Test loss: {loss:.4f}")

            self.is_trained = True
            return True

        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            logger.exception("Detailed training error:")
            return False

    def predict(self, features):
        """
        Predict if audio contains a scream
        Returns: (prediction, confidence)
        """
        try:
            if not self.is_trained:
                raise ValueError("Model not trained")

            # Make prediction
            prediction = self.model.predict(features)
            confidence = np.max(prediction)
            predicted_class = np.argmax(prediction)

            # Convert to boolean (True for scream, False for non-scream)
            is_scream = bool(predicted_class == 1)

            return is_scream, float(confidence)

        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            logger.exception("Detailed prediction error:")
            raise

    def save_model(self, filepath):
        """Save the trained model and label encoder"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        try:
            self.model.save(f"{filepath}_keras.h5")
            joblib.dump(self.label_encoder, f"{filepath}_encoder.joblib")
            logger.info(f"Model saved successfully to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    def load_model(self, filepath):
        """Load a trained model and label encoder"""
        try:
            self.model = models.load_model(f"{filepath}_keras.h5")
            self.label_encoder = joblib.load(f"{filepath}_encoder.joblib")
            self.is_trained = True
            logger.info(f"Model loaded successfully from {filepath}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

# Initialize global model instance
model = ScreamDetectionModel()

def train_model(features, labels):
    """Train the global model instance"""
    return model.train(features, labels)

def predict_scream(features):
    """Make prediction using the global model instance"""
    return model.predict(features)