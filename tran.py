from flask import Flask, request, jsonify
from functools import wraps
import joblib
import numpy as np
import tensorflow as tf
import os

app = Flask(__name__)

# Dummy credentials
USERS = {
    "admin": "1234",
    "user": "test"
}

# Auth Decorator
def require_auth(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        auth = request.authorization
        if not auth or USERS.get(auth.username) != auth.password:
            return jsonify({'message': 'Unauthorized'}), 401
        return f(*args, **kwargs)
    return wrapper

# Load model/scaler
MODEL = tf.keras.models.load_model("model_files/fraud_detection_model.h5")
SCALER = joblib.load("model_files/scaler.joblib")

@app.route('/predict', methods=['POST'])
@require_auth
def predict():
    data = request.get_json()
    try:
        input_array = np.array([[
            data['amt'], data['lat'], data['long'],
            data['city_pop'], data['unix_time'],
            data['merch_lat'], data['merch_long']
        ]])
        input_scaled = SCALER.transform(input_array)
        prediction = MODEL.predict(input_scaled)[0][0]
        return jsonify({
            "fraud_probability": round(float(prediction), 4),
            "fraudulent": prediction > 0.3
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
