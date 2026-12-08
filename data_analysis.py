
import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/train.csv")

# Display first 5 rows
print("FIRST FIVE ROWS:")
print(data.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(data.info())

# Check dataset shape
print("\nDATASET SHAPE:")
print(data.shape)

# Check missing values
print("\nMISSING VALUES:")
print(data.isnull().sum())

# Display statistical summary
print("\nSTATISTICAL SUMMARY:")
print(data.describe())

# Display house prices
print("\nHOUSE PRICES:")
print(data["SalePrice"].head())
