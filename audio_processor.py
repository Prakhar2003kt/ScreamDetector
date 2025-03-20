import librosa
import numpy as np
import logging

logger = logging.getLogger(__name__)

def process_audio(file_path, sr=22050, duration=5):
    """
    Process audio file and extract MFCC features
    """
    try:
        logger.info(f"Processing audio file: {file_path}")

        # Load audio file
        logger.debug(f"Loading audio with sample rate {sr} Hz and duration {duration}s")
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
        logger.debug(f"Audio loaded successfully, length: {len(y)} samples")

        # Extract MFCC features
        logger.debug("Extracting MFCC features")
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        logger.debug(f"MFCC features shape: {mfccs.shape}")

        # Calculate statistics over time
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)

        # Extract additional features
        logger.debug("Extracting spectral features")
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

        # Combine features
        features = np.concatenate([
            mfccs_mean,
            mfccs_std,
            np.mean(spectral_centroids),
            np.mean(spectral_rolloff)
        ])

        features_reshaped = features.reshape(1, -1)  # Reshape for sklearn compatibility
        logger.info(f"Feature extraction completed successfully. Feature vector shape: {features_reshaped.shape}")

        return features_reshaped

    except Exception as e:
        logger.error(f"Error processing audio file: {str(e)}")
        logger.exception("Detailed audio processing error:")
        raise