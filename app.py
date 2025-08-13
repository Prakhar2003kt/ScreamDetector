import os
import logging
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from audio_processor import process_audio
from ml_model import model, predict_scream

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET")

# Configure upload settings
import tempfile
UPLOAD_FOLDER = tempfile.gettempdir()
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load the trained model at startup
try:
    model.load_model()
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    logger.warning("App will start but predictions may not work correctly")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_audio():
    """Handle audio file upload and analysis"""
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        file = request.files['audio']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': f'Invalid file type. Supported formats: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Process audio and extract features
            try:
                features = process_audio(filepath)
                logger.debug(f"Extracted features shape: {features.shape}")
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
            except Exception as e:
                logger.error(f"Error processing audio: {str(e)}")
                return jsonify({'error': 'Error processing audio file. Please ensure the file is not corrupted.'}), 500

            # Make prediction
            try:
                prediction, confidence = predict_scream(features)
                logger.debug(f"Prediction: {prediction}, Confidence: {confidence:.4f}")
            except Exception as e:
                logger.error(f"Error making prediction: {str(e)}")
                return jsonify({'error': 'Error analyzing audio content'}), 500

            # Clean up
            try:
                os.remove(filepath)
            except Exception as e:
                logger.warning(f"Failed to remove temporary file {filepath}: {str(e)}")

            return jsonify({
                'result': prediction,
                'confidence': float(confidence),
                'status': 'success'
            })

        except Exception as e:
            logger.error(f"Error saving or processing file: {str(e)}")
            return jsonify({'error': 'Error processing audio file'}), 500

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred'}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File is too large'}), 413