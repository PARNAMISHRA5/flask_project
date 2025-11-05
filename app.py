from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import numpy as np
from models.mnist_model import MNISTModel
from models.spam_model import SpamModel

app = Flask(__name__)
CORS(app)

# Initialize models
mnist_model = MNISTModel()
spam_model = SpamModel()

# Home route
@app.route('/')
def index():
    return render_template('index.html')

# MNIST Routes
@app.route('/mnist')
def mnist_page():
    return render_template('mnist.html')

@app.route('/predict_digit', methods=['POST'])
def predict_digit():
    try:
        data = request.get_json()
        pixels = data.get('pixels', [])

        if len(pixels) != 784:
            return jsonify({'error': 'Invalid input. Expected 784 pixel values.'}), 400

        preds, probs = mnist_model.predict(pixels)

        # Normalize preds to a single label
        if isinstance(preds, list):
            pred_label = int(preds[0])
        elif isinstance(preds, (np.ndarray,)):
            pred_label = int(preds[0]) if preds.size > 1 else int(preds.item())
        else:
            pred_label = int(preds)

        probs_arr = np.asarray(probs)
        if probs_arr.ndim == 1:
            confidence = float(probs_arr[pred_label])
        else:
            confidence = float(probs_arr[0][pred_label])

        return jsonify({
            'prediction': pred_label,
            'confidence': confidence,
            'message': f'Predicted Digit: {pred_label}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Spam Detection Routes
@app.route('/spam')
def spam_page():
    return render_template('spam.html')

@app.route('/predict_spam', methods=['POST'])
def predict_spam():
    try:
        data = request.get_json()
        text = data.get('text', '')

        if not text:
            return jsonify({'error': 'No text provided'}), 400

        prediction, probability = spam_model.predict(text)

        return jsonify({
            'prediction': prediction,
            'probability': float(probability),
            'is_spam': prediction == 'spam',
            'message': f'This message is {"SPAM" if prediction == "spam" else "NOT SPAM"}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# REST API Demo Route
@app.route('/api-demo')
def api_demo():
    return render_template('api_demo.html')

# REST API Endpoints
@app.route('/api/mnist', methods=['POST'])
def api_mnist():
    """REST API endpoint for MNIST prediction"""
    try:
        data = request.get_json()
        pixels = data.get('pixels', [])

        if len(pixels) != 784:
            return jsonify({
                'status': 'error',
                'message': 'Invalid input. Expected 784 pixel values.'
            }), 400

        preds, probs = mnist_model.predict(pixels)

        # Normalize preds to a single label
        if isinstance(preds, list):
            pred_label = int(preds[0])
        elif isinstance(preds, (np.ndarray,)):
            pred_label = int(preds[0]) if preds.size > 1 else int(preds.item())
        else:
            pred_label = int(preds)

        probs_arr = np.asarray(probs)
        if probs_arr.ndim == 1:
            confidence = float(probs_arr[pred_label])
        else:
            confidence = float(probs_arr[0][pred_label])

        return jsonify({
            'status': 'success',
            'prediction': pred_label,
            'confidence': confidence
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/spam', methods=['POST'])
def api_spam():
    """REST API endpoint for spam detection"""
    try:
        data = request.get_json()
        text = data.get('text', '')

        if not text:
            return jsonify({
                'status': 'error',
                'message': 'No text provided'
            }), 400

        prediction, probability = spam_model.predict(text)

        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'probability': float(probability),
            'is_spam': prediction == 'spam'
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/info', methods=['GET'])
def api_info():
    """GET endpoint to display API information"""
    return jsonify({
        'status': 'success',
        'message': 'Flask ML API',
        'version': '1.0',
        'endpoints': {
            'mnist': '/api/mnist (POST)',
            'spam': '/api/spam (POST)',
            'info': '/api/info (GET)'
        }
    }), 200

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('datasets', exist_ok=True)

    # Train models if not already trained
    print("Initializing models...")
    mnist_model.load_or_train()
    spam_model.load_or_train()

    print("\n" + "="*50)
    print("🚀 Flask ML Application Starting...")
    print("="*50)
    print("\n📱 Access the application at: http://127.0.0.1:5000")
    print("\n📚 Available routes:")
    print("   • Home: http://127.0.0.1:5000/")
    print("   • MNIST: http://127.0.0.1:5000/mnist")
    print("   • Spam: http://127.0.0.1:5000/spam")
    print("   • API Demo: http://127.0.0.1:5000/api-demo")
    print("\n🔌 API Endpoints:")
    print("   • POST /api/mnist")
    print("   • POST /api/spam")
    print("   • GET /api/info")
    print("\n" + "="*50 + "\n")

    app.run(debug=True, port=5000)
