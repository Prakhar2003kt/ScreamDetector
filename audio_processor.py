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
        y, sr = librosa.load(file_path, mono=True)
        features = []

        if mfcc:
            mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)
            features.extend(mfccs)

        if chroma:
            chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
            features.extend(chroma)

        if mel:
            mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)
            features.extend(mel)

        return np.array(features)

    except Exception as e:
        logger.error(f"Error processing audio file: {str(e)}")
        logger.exception("Detailed audio processing error:")
        raise ValueError("Failed to extract audio features")

def process_audio(file_path):
    """
    Wrapper function to maintain compatibility with existing code
    """
    try:
        features = extract_features(file_path)
        return features.reshape(1, -1)  # Reshape for model compatibility
    except Exception as e:
        logger.error(f"Error in process_audio: {str(e)}")
        raise