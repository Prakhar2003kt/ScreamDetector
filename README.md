# EchoSafe - Human Scream Detection System

An AI-powered audio surveillance system for detecting human screams using Flask and Machine Learning, designed for public safety applications.

## Features

- Advanced audio analysis for human scream detection
- User-friendly web interface for uploading and analyzing audio files
- Pre-trained ML model using TensorFlow/Keras
- Support for multiple audio formats (WAV, MP3, OGG)
- Real-time analysis results with confidence scores

## Setup

1. The project is configured to run on Replit. Just click Run to start the application.

2. Dataset structure:
   - `dataset/positive/positive/` - Audio files containing human screams
   - `dataset/negative/negative/` - Audio files without screams (background noise, speech, etc.)

## Training the Model

To train the model with your own dataset:

1. Place your audio files in the appropriate directories:
   - Scream audio files in `dataset/positive/positive/`
   - Non-scream audio files in `dataset/negative/negative/`

2. Run the training script:
```bash
python train.py
```

The trained model will be saved as `scream_detection_model.keras`.

## Running the Application

1. Click the Run button on Replit to start the application.
2. Access the web interface through your Replit URL.
3. Upload an audio file using the web interface.
4. The system will analyze the audio and display whether a scream was detected along with a confidence score.
5. Use the web interface to test multiple audio files as needed.

## Technical Details

### Machine Learning Implementation
- Feature extraction using librosa (MFCCs, chroma, mel-spectrograms)
- Neural network classification using TensorFlow/Keras
- Dense layers with dropout for regularization
- Binary classification (scream/no scream)

### Audio Processing
- Multi-format audio support (WAV, MP3, OGG)
- Audio feature extraction focusing on spectral properties
- Time-domain analysis converted to frequency-domain features

## File Structure

- `app.py` - Main Flask application with routes and API endpoints
- `audio_processor.py` - Audio processing and feature extraction using librosa
- `ml_model.py` - Machine learning model implementation (TensorFlow/Keras)
- `main.py` - Entry point for the application
- `train.py` - Script for training the model with the provided dataset
- `templates/` - HTML templates for the web interface
- `static/js/main.js` - Frontend JavaScript for handling file uploads
- `dataset/` - Training dataset with positive (scream) and negative (non-scream) samples

## Notes

- Maximum file size: 16MB
- Supported audio formats: WAV, MP3, OGG
- Model training requires both positive (scream) and negative (non-scream) samples
- The system provides both classification results and confidence scores
- The model has been pre-trained with your provided dataset
