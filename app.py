from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# =========================
# LOAD MODEL AND SCALER
# =========================

model = pickle.load(open('placement_model.pkl', 'rb'))

scaler = pickle.load(open('scaler.pkl', 'rb'))


# =========================
# HOME PAGE
# =========================

@app.route('/')
def home():
    return render_template('index.html')


# =========================
# PREDICTION ROUTE
# =========================

@app.route('/predict', methods=['POST'])
def predict():

    # Get data from form
    cgpa = float(request.form['cgpa'])
    iq = float(request.form['iq'])

    # Convert into numpy array
    features = np.array([[cgpa, iq]])

    # Scale the input
    features = scaler.transform(features)

    # Predict
    prediction = model.predict(features)

    # Convert prediction into text
    if prediction[0] == 1:
        result = "Placed"
    else:
        result = "Not Placed"

    # Send result back to HTML
    return render_template(
        'index.html',
        prediction_text=result
    )


# =========================
# RUN APP
# =========================

if __name__ == "__main__":
    app.run(debug=True)