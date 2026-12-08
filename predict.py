
import joblib
import pandas as pd

# Load trained model
model = joblib.load("house_price_model.pkl")

# Get user input
area = float(input("Enter house area (sq.ft): "))
bedrooms = int(input("Enter number of bedrooms: "))

# Create input dataset
new_house = pd.DataFrame({
    "GrLivArea": [area],
    "BedroomAbvGr": [bedrooms]
})

# Predict house price
prediction = model.predict(new_house)

# Display result
print("\n========== HOUSE PRICE PREDICTION ==========")
print("House Area:", area, "sq.ft")
print("Bedrooms:", bedrooms)
print("Predicted House Price:", round(prediction[0], 2))
