import os
import numpy as np
from audio_processor import process_audio
from ml_model import train_model
import logging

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
    for filename in os.listdir(scream_dir):
        if filename.endswith(('.wav', '.mp3', '.ogg')):
            try:
                filepath = os.path.join(scream_dir, filename)
                feature_vector = process_audio(filepath)
                features.append(feature_vector.flatten())
                labels.append(1)  # 1 for scream
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
    
    # Process non-scream audio files
    for filename in os.listdir(non_scream_dir):
        if filename.endswith(('.wav', '.mp3', '.ogg')):
            try:
                filepath = os.path.join(non_scream_dir, filename)
                feature_vector = process_audio(filepath)
                features.append(feature_vector.flatten())
                labels.append(0)  # 0 for non-scream
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
    
    return np.array(features), np.array(labels)

def main():
    """
    Main training function
    Usage: Place scream audio files in 'dataset/scream' directory
           and non-scream audio files in 'dataset/non_scream' directory
    """
    logger.info("Starting model training...")
    
    # Define dataset directories
    scream_dir = 'dataset/scream'
    non_scream_dir = 'dataset/non_scream'
    
    # Create directories if they don't exist
    os.makedirs(scream_dir, exist_ok=True)
    os.makedirs(non_scream_dir, exist_ok=True)
    
    # Check if dataset exists
    if not os.listdir(scream_dir) or not os.listdir(non_scream_dir):
        logger.error("Dataset directories are empty. Please add audio files to:")
        logger.error(f"Scream audio files: {scream_dir}")
        logger.error(f"Non-scream audio files: {non_scream_dir}")
        return
    
    # Load and process dataset
    logger.info("Loading and processing dataset...")
    features, labels = load_dataset(scream_dir, non_scream_dir)
    
    if len(features) == 0:
        logger.error("No valid audio files found in dataset directories")
        return
    
    logger.info(f"Dataset loaded: {len(features)} samples")
    logger.info(f"Scream samples: {np.sum(labels)}")
    logger.info(f"Non-scream samples: {len(labels) - np.sum(labels)}")
    
    # Train model
    logger.info("Training model...")
    success = train_model(features, labels)
    
    if success:
        logger.info("Model training completed successfully!")
    else:
        logger.error("Model training failed!")

if __name__ == "__main__":
    main()
