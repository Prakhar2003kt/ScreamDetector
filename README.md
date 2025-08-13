# EchoSafe - Human Scream Detection System

An AI-powered audio surveillance system for detecting human screams using Flask and Machine Learning, designed for public safety applications.

![EchoSafe Logo](generated-icon.png)

## 🚀 Features

- **Advanced Audio Analysis**: Machine learning-based human scream detection
- **User-Friendly Web Interface**: Simple upload and analyze functionality
- **Pre-trained ML Model**: Ready-to-use TensorFlow/Keras model
- **Multiple Audio Formats**: Support for WAV, MP3, and OGG files
- **Real-time Results**: Instant analysis with confidence scores
- **Cross-Platform**: Works on Windows, macOS, and Linux

## 🛠️ Technology Stack

- **Backend**: Flask (Python web framework)
- **Machine Learning**: TensorFlow/Keras
- **Audio Processing**: librosa, soundfile
- **Frontend**: HTML, CSS, JavaScript
- **Data Processing**: NumPy, scikit-learn

## 📋 Prerequisites

- Python 3.11 or higher
- pip (Python package installer)

## ⚡ Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/ScreamDetector.git
cd ScreamDetector
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python main.py
```

### 4. Access the Web Interface
Open your browser and go to: `http://localhost:5000`

## 📁 Project Structure

```
ScreamDetector/
├── app.py                      # Main Flask application
├── audio_processor.py          # Audio processing and feature extraction
├── ml_model.py                # Machine learning model implementation
├── main.py                    # Application entry point
├── train.py                   # Model training script
├── scream_detection_model.keras # Pre-trained model
├── templates/                  # HTML templates
├── static/                     # CSS, JS, and static assets
├── dataset/                    # Training dataset
│   ├── positive/              # Scream audio samples
│   └── negative/              # Non-scream audio samples
└── README.md                  # This file
```

## 🎯 How It Works

1. **Audio Upload**: Users upload audio files through the web interface
2. **Feature Extraction**: The system extracts audio features using librosa:
   - MFCCs (Mel-frequency cepstral coefficients)
   - Chroma features
   - Mel-spectrograms
3. **ML Prediction**: The pre-trained neural network analyzes the features
4. **Results**: Returns prediction (scream/no scream) with confidence score

## 🧠 Machine Learning Model

- **Architecture**: Dense neural network with dropout layers
- **Input**: 153-dimensional feature vector
- **Output**: Binary classification (scream/no scream)
- **Training**: 150 epochs with Adam optimizer
- **Performance**: High accuracy on scream detection

## 📊 Dataset

The model is trained on a curated dataset of:
- **Positive samples**: Human screams, distress calls
- **Negative samples**: Background noise, speech, music

## 🔧 Customization

### Training Your Own Model
```bash
python train.py
```

### Adding New Audio Samples
1. Place scream audio files in `dataset/positive/positive/`
2. Place non-scream audio files in `dataset/negative/negative/`
3. Retrain the model using `train.py`

## 🌐 API Endpoints

- `GET /` - Main web interface
- `POST /analyze` - Audio analysis endpoint

## 📝 Configuration

- **Max file size**: 16MB
- **Supported formats**: WAV, MP3, OGG
- **Port**: 5000 (configurable in main.py)

## 🚨 Troubleshooting

### Common Issues

1. **"Module not found" errors**
   ```bash
   pip install -r requirements.txt
   ```

2. **Port already in use**
   - Wait a moment and try again
   - Or change the port in `main.py`

3. **Model loading errors**
   - Ensure `scream_detection_model.keras` is present
   - Check file permissions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Audio processing libraries: librosa, soundfile
- Machine learning framework: TensorFlow/Keras
- Web framework: Flask
- Audio dataset contributors

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Open an issue on GitHub
3. Review the logs in your terminal

---

**Note**: This system is designed for educational and research purposes. Always ensure compliance with local laws and regulations when deploying audio surveillance systems.
