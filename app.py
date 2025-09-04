from flask import Flask, render_template, request
import pickle
import numpy as np

# ⚙️ Initialize Flask
app = Flask(__name__)

# 📥 Load models & scaler
lr_model = pickle.load(open("model.pkl", "rb"))
rf_model = pickle.load(open("rf_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    comparison = None  # store both model predictions

    if request.method == "POST":
        try:
            # 📝 Get inputs
            sqft = float(request.form["Square_Footage"])
            bedrooms = int(request.form["Num_Bedrooms"])
            bathrooms = int(request.form["Num_Bathrooms"])
            year = int(request.form["Year_Built"])
            lot = float(request.form["Lot_Size"])
            garage = int(request.form["Garage_Size"])
            quality = int(request.form["Neighborhood_Quality"])
            model_choice = request.form["model"]

            # 📊 Arrange features
            features = np.array([[sqft, bedrooms, bathrooms, year, lot, garage, quality]])
            features_scaled = scaler.transform(features)

            # 🔮 Predict with chosen model
            if model_choice == "Linear":
                prediction_value = lr_model.predict(features_scaled)[0]
            else:
                prediction_value = rf_model.predict(features_scaled)[0]

            prediction = f"${prediction_value:,.2f}"

            # 📊 Compare both models
            lr_pred = lr_model.predict(features_scaled)[0]
            rf_pred = rf_model.predict(features_scaled)[0]

            comparison = {
                "Linear Regression": f"${lr_pred:,.2f}",
                "Random Forest": f"${rf_pred:,.2f}"
            }

        except Exception as e:
            prediction = "Invalid Input"
            comparison = None
            print("Error:", e)

    return render_template("index.html", prediction=prediction, comparison=comparison)

if __name__ == "__main__":
    app.run(debug=True)
