import librosa
import numpy as np
import logging

logger = logging.getLogger(__name__)

def process_audio(file_path, sr=22050, duration=5):
    """
    Process audio file and extract MFCC features
    """
    try:
        # Load audio file
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Calculate statistics over time
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        
        # Extract additional features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        
        # Combine features
        features = np.concatenate([
            mfccs_mean,
            mfccs_std,
            np.mean(spectral_centroids),
            np.mean(spectral_rolloff)
        ])
        
        return features.reshape(1, -1)  # Reshape for sklearn compatibility
        
    except Exception as e:
        logger.error(f"Error processing audio file: {str(e)}")
        raise
