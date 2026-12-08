
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# 1. Load dataset
data = pd.read_csv("dataset/train.csv")

# 2. Select features and target
X = data[["GrLivArea", "BedroomAbvGr"]]
y = data["SalePrice"]

# 3. Handle missing values
X = X.fillna(X.median())

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create model
model = LinearRegression()

# 6. Train model
model.fit(X_train, y_train)

print("Model training completed!")

# 7. Predict prices
y_pred = model.predict(X_test)

print("\nActual vs Predicted:")
for i in range(5):
    print("Actual:", y_test.iloc[i],
          "Predicted:", round(y_pred[i], 2))

# 8. Evaluate model
print("\nModel Performance:")

print("R2 Score:", r2_score(y_test, y_pred))

print("MSE:", mean_squared_error(y_test, y_pred))

import matplotlib.pyplot as plt

# Create scatter plot
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

# Add labels and title
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

# Display graph
plt.show()

import joblib

# Save trained model
joblib.dump(model, "house_price_model.pkl")

print("Model saved successfully!")
