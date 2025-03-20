# Scream Detection AI

An AI-powered audio surveillance system for detecting screams using Flask and Machine Learning.

## Features

- Real-time audio analysis for scream detection
- Web interface for uploading and analyzing audio files
- Pre-trained ML model using TensorFlow
- Support for multiple audio formats (WAV, MP3, OGG)

## Setup

1. The project is configured to run on Replit. Just import it and Replit will handle all dependencies automatically.

2. Required datasets are in:
   - `dataset/scream/positive/` - Audio files containing screams
   - `dataset/non_scream/negative/` - Audio files without screams

## Training the Model

To train the model with your own dataset:

1. Place your audio files in the appropriate directories:
   - Scream audio files in `dataset/scream/positive/`
   - Non-scream audio files in `dataset/non_scream/negative/`

2. Run the training script:
```bash
python train.py
```

The trained model will be saved as `scream_detection_model.keras`.

## Running the Application

1. The application will start automatically on Replit.
2. Access the web interface through your Replit URL.
3. Upload an audio file using the web interface.
4. The system will analyze the audio and display whether a scream was detected.

## File Structure

- `app.py` - Main Flask application
- `audio_processor.py` - Audio processing and feature extraction
- `ml_model.py` - Machine learning model implementation
- `train.py` - Model training script
- `templates/` - HTML templates
- `static/` - Static files (JS, CSS)
- `dataset/` - Training dataset

## Notes

- Maximum file size: 16MB
- Supported audio formats: WAV, MP3, OGG
- Model training requires both positive (scream) and negative (non-scream) samples
