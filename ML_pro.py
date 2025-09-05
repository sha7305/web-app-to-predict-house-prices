from flask import Flask, render_template, request
import pandas as pd
import joblib

# Load the trained model
model_path = r"C:\Users\LENOVO\Documents\ML_project 1\house_price_model.pkl"
model = joblib.load(model_path)

# Create Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Collect user inputs
        bedrooms = int(request.form.get('bedrooms', 0))
        bathrooms = float(request.form.get('bathrooms', 0))
        area_sqft = float(request.form.get('size_sqft', 0))  # Changed to match 'Area(sqft)'
        location = request.form.get('location', '')

        # Match column names with the model's expected schema
        custom_data = pd.DataFrame({
            "Bedrooms": [bedrooms],
            "Bathrooms": [bathrooms],
            "Area(sqft)": [area_sqft],  # Fixed column name
            "Location": [location]
        })

        # Make prediction safely
        try:
            predicted_price = model.predict(custom_data)[0]
            result_text = f"Predicted Price: ₹{predicted_price:,.2f}"
        except Exception as e:
            result_text = f"Error: {str(e)}"

        return render_template('index.html', prediction=result_text)

if __name__ == "__main__":
    app.run(debug=True)
