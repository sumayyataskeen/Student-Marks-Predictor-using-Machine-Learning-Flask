# -*- coding: utf-8 -*-

import os
import logging
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Allow configuring the model path via environment variable, fall back to a local filename
default_model_path = os.path.join(os.path.dirname(__file__), 'student_mark_predictor.pkl')
model_path = os.environ.get('MODEL_PATH', default_model_path)

model = None
try:
    model = joblib.load(model_path)
    logger.info(f"Loaded model from: {model_path}")
except Exception as e:
    logger.error(f"Failed to load model from {model_path}: {e}")
    model = None

df = pd.DataFrame()


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    global df

    if model is None:
        return render_template('index.html', prediction_text='Model not available. Please check server logs or set MODEL_PATH.')

    # Parse and validate input values (allow floats)
    form_values = list(request.form.values())
    try:
        input_features = [float(x) for x in form_values]
    except Exception:
        return render_template('index.html', prediction_text='Invalid input. Please enter numeric values for study hours.')

    if len(input_features) == 0:
        return render_template('index.html', prediction_text='No input received.')

    # Assume first value is study hours
    hours = input_features[0]
    if hours < 0 or hours > 24:
        return render_template('index.html', prediction_text='Please enter valid hours between 0 and 24.')

    # Prepare features for prediction (reshape to 2D)
    features_array = np.array(input_features).reshape(1, -1)

    try:
        pred = model.predict(features_array)
        # handle various shapes
        output = float(np.array(pred).ravel()[0])
        output = round(output, 2)
    except Exception as e:
        logger.exception('Prediction failed')
        return render_template('index.html', prediction_text='Prediction failed. Check server logs for details.')

    # Append single-row record to df and save
    try:
        new_row = pd.DataFrame({'Study Hours': [hours], 'Predicted Output': [output]})
        df = pd.concat([df, new_row], ignore_index=True)
        logger.info(f"Appending record: hours={hours}, output={output}")
        df.to_csv('smp_data_from_app.csv', index=False)
    except Exception:
        logger.exception('Failed to save prediction to CSV')

    return render_template('index.html', prediction_text=f'You will get [{output}%] marks when you study [{hours}] hours per day.')


@app.route('/health', methods=['GET'])
def health():
    """Simple health check endpoint. Returns model load status and a 200 response."""
    status = {
        'model_loaded': model is not None,
        'model_path': model_path if model is not None else None
    }
    # Return a simple text summary in the HTML template if available, otherwise plain text
    return status, 200

if __name__ == "__main__":
    # Keep host/port configurable via env vars if desired
    host = os.environ.get('FLASK_RUN_HOST', '127.0.0.1')
    port = int(os.environ.get('FLASK_RUN_PORT', 5000))
    app.run(host=host, port=port)

    