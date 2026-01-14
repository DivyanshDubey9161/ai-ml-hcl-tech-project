from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([[
        data["rooms"],
        data["bathrooms"],
        data["lot_size_sqft"],
        data["building_age_years"],
        data["distance_city_center_km"],
        data["crime_rate_index"],
        data["school_rating"],
        data["public_transport_score"],
        data["parking_spots"],
        data["has_garden"],
        data["has_pool"],
        data["floor_number"],
        data["material_quality_score"],
        data["energy_efficiency_rating"],
        data["property_tax_rate_percent"],
        data["hoa_fee_monthly"],
        data["proximity_to_park_km"],
        data["noise_level_index"],
        data["maintenance_cost_monthly"],
        data["internet_speed_mbps"]
    ]])

    prediction = model.predict(features)[0]

    return jsonify({
        "predicted_price": round(prediction, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
