import librosa
import numpy as np
import logging
import os

logger = logging.getLogger(__name__)

def extract_features(file_path, mfcc=True, chroma=True, mel=True):
    """
    Extract features from audio files using librosa
    Based on the provided implementation
    """
    try:
        # Validate file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        logger.info(f"Processing audio file: {file_path}")

        # Load audio file
        try:
            y, sr = librosa.load(file_path, mono=True)
        except Exception as e:
            logger.error(f"Error loading audio file: {str(e)}")
            raise ValueError("Failed to load audio file. Please ensure it's a valid audio format.")

        if len(y) == 0:
            raise ValueError("Audio file is empty or couldn't be read properly")

        logger.debug(f"Audio loaded successfully, length: {len(y)} samples")

        # Extract features
        features = []

        if mfcc:
            logger.debug("Extracting MFCC features")
            mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)
            features.extend(mfccs)

        if chroma:
            logger.debug("Extracting Chroma features")
            chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
            features.extend(chroma)

        if mel:
            logger.debug("Extracting Mel spectrogram")
            mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)
            features.extend(mel)

        features = np.array(features)
        logger.info(f"Feature extraction completed successfully. Feature vector shape: {features.shape}")

        return features.reshape(1, -1)  # Reshape for model compatibility

    except Exception as e:
        logger.error(f"Error processing audio file: {str(e)}")
        logger.exception("Detailed audio processing error:")
        raise ValueError("Failed to extract audio features. The file might be corrupted or in an unsupported format.")

def process_audio(file_path):
    """
    Wrapper function to maintain compatibility with existing code
    """
    return extract_features(file_path)