import joblib
import pandas as pd

# Load saved files
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoder = joblib.load("models/label_encoder.pkl")

print("=" * 40)
print(" FRAUD DETECTION SYSTEM ")
print("=" * 40)

amount = float(input("Amount: "))

transaction_hour = int(input("Transaction Hour (0-23): "))

print("\nMerchant Categories")

categories = list(encoder.classes_)

for i, category in enumerate(categories):
    print(f"{i+1}. {category}")

choice = int(input("Choose Category: "))

merchant_category = encoder.transform(
    [categories[choice-1]]
)[0]

foreign_transaction = int(
    input("Foreign Transaction (0/1): ")
)

location_mismatch = int(
    input("Location Mismatch (0/1): ")
)

device_trust_score = float(
    input("Device Trust Score: ")
)

velocity_last_24h = int(
    input("Velocity Last 24 Hours: ")
)

cardholder_age = int(
    input("Cardholder Age: ")
)

new_transaction = pd.DataFrame({
    "amount":[amount],
    "transaction_hour":[transaction_hour],
    "merchant_category":[merchant_category],
    "foreign_transaction":[foreign_transaction],
    "location_mismatch":[location_mismatch],
    "device_trust_score":[device_trust_score],
    "velocity_last_24h":[velocity_last_24h],
    "cardholder_age":[cardholder_age]
})

new_transaction_scaled = scaler.transform(new_transaction)

prediction = model.predict(new_transaction_scaled)[0]

probability = model.predict_proba(new_transaction_scaled)[0][1]

print("\n" + "=" * 40)

if prediction == 1:
    print("Prediction : FRAUD")
else:
    print("Prediction : GENUINE")

print(f"Fraud Probability : {probability*100:.2f}%")

print("=" * 40)