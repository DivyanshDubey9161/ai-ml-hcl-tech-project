import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

data = {
    "rooms": np.random.randint(1, 6, n),
    "bathrooms": np.random.randint(1, 4, n),
    "lot_size_sqft": np.random.randint(500, 5000, n),
    "building_age_years": np.random.randint(0, 50, n),
    "distance_city_center_km": np.random.uniform(1, 30, n),
    "crime_rate_index": np.random.uniform(0, 100, n),
    "school_rating": np.random.uniform(1, 10, n),
    "public_transport_score": np.random.uniform(1, 10, n),
    "parking_spots": np.random.randint(0, 4, n),
    "has_garden": np.random.randint(0, 2, n),
    "has_pool": np.random.randint(0, 2, n),
    "floor_number": np.random.randint(0, 20, n),
    "material_quality_score": np.random.uniform(1, 10, n),
    "energy_efficiency_rating": np.random.uniform(1, 10, n),
    "property_tax_rate_percent": np.random.uniform(0.5, 3.0, n),
    "hoa_fee_monthly": np.random.uniform(0, 5000, n),
    "proximity_to_park_km": np.random.uniform(0.1, 5, n),
    "noise_level_index": np.random.uniform(20, 90, n),
    "maintenance_cost_monthly": np.random.uniform(500, 5000, n),
    "internet_speed_mbps": np.random.uniform(10, 1000, n),
}

df = pd.DataFrame(data)

# Linear price generation (mostly linear → matches your project theory)
df["price"] = (
    df["rooms"] * 500000 +
    df["bathrooms"] * 300000 +
    df["lot_size_sqft"] * 200 +
    df["material_quality_score"] * 100000 -
    df["distance_city_center_km"] * 40000 -
    df["crime_rate_index"] * 1500 +
    np.random.normal(0, 200000, n)
)

# Create data folder if not exists
import os
os.makedirs("data", exist_ok=True)

df.to_csv("data/synthetic_real_estate_20_features.csv", index=False)

print("✅ Dataset generated at data/synthetic_real_estate_20_features.csv")


