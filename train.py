import os
import numpy as np
from audio_processor import extract_features
from ml_model import train_model
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_dataset(scream_dir, non_scream_dir):
    """
    Load and process audio files from directories
    Returns: features array, labels array
    """
    features = []
    labels = []

    # Process scream audio files
    logger.info("Processing scream audio files...")
    for filename in os.listdir(scream_dir):
        if filename.endswith(('.wav', '.mp3', '.ogg')):
            try:
                filepath = os.path.join(scream_dir, filename)
                feature_vector = extract_features(filepath)
                features.append(feature_vector)
                labels.append(1)  # 1 for scream
                logger.debug(f"Processed scream file: {filename}")
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")

    # Process non-scream audio files
    logger.info("Processing non-scream audio files...")
    for filename in os.listdir(non_scream_dir):
        if filename.endswith(('.wav', '.mp3', '.ogg')):
            try:
                filepath = os.path.join(non_scream_dir, filename)
                feature_vector = extract_features(filepath)
                features.append(feature_vector)
                labels.append(0)  # 0 for non-scream
                logger.debug(f"Processed non-scream file: {filename}")
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")

    features = np.array(features)
    labels = np.array(labels)

    # Convert labels to categorical
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    labels = to_categorical(labels)

    return features, labels

def main():
    """
    Main training function
    """
    logger.info("Starting model training...")

    # Define dataset directories
    scream_dir = 'dataset/positive/positive'
    non_scream_dir = 'dataset/negative/negative'

    # Check if dataset exists
    if not os.path.exists(scream_dir) or not os.path.exists(non_scream_dir):
        logger.error("Dataset directories not found!")
        return

    # Load and process dataset
    logger.info("Loading and processing dataset...")
    features, labels = load_dataset(scream_dir, non_scream_dir)

    if len(features) == 0:
        logger.error("No valid audio files found in dataset directories")
        return

    logger.info(f"Dataset loaded: {len(features)} samples")
    logger.info(f"Feature vector shape: {features.shape}")

    # Train model
    logger.info("Training model...")
    success = train_model(features, labels)

    if success:
        logger.info("Model training completed successfully!")
    else:
        logger.error("Model training failed!")

if __name__ == "__main__":
    main()