import pandas as pd

# import functions (we will adapt slightly)
from EV_Status_Model import model_status, x_encoded,EV_Status_Features
from Electric_Price_UP_Model import model_electric, x_price_encoded,Electric_price_feature_Imp

# ===============================
# USER INPUT
# ===============================

print("\n--- Enter Charger Details ---")

city = input("City: ")
charger_type = input("Charger Type (Fast/Slow): ")
power = float(input("Power (kW): "))
temperature = float(input("Temperature (°C): "))
traffic = int(input("Traffic Level (1-10): "))
maintenance = float(input("Maintenance Score (0-1): "))
last_service = int(input("Last Service Days: "))
sessions = int(input("Sessions Count: "))
charging_time = int(input("Charging Time (minutes): "))
time_of_day = input("Time of Day: ")
peak_demand = int(input("Peak Demand (0/1): "))
grid_supply = float(input("Grid Supply: "))

# ===============================
# CREATE DATA
# ===============================

user_data = pd.DataFrame({
    'City': [city],
    'Charger_Type': [charger_type],
    'Power_kW': [power],
    'Temperature': [temperature],
    'Traffic_Level': [traffic],
    'Maintenance_Score': [maintenance],
    'Last_Service_Days': [last_service],
    'Sessions_Count': [sessions],
    'Charging_Time': [charging_time],
    'Time_of_Day': [time_of_day],
    'Peak_Demand': [peak_demand],
    'Grid_Supply': [grid_supply]
})

# ===============================
# STATUS PREDICTION
# ===============================

user_encoded_status = pd.get_dummies(user_data)
user_encoded_status = user_encoded_status.reindex(columns=x_encoded.columns, fill_value=0)

status_prediction = model_status.predict(user_encoded_status)

# ===============================
# FINAL DECISION
# ===============================

if status_prediction[0] == 1:
    print("\n✅ Charger Status: UP")
    print(EV_Status_Features)

    # PRICE PREDICTION
    user_encoded_price = pd.get_dummies(user_data)
    user_encoded_price = user_encoded_price.reindex(
        columns=x_price_encoded.columns,
        fill_value=0
    )

    price_prediction = model_electric.predict(user_encoded_price)[0]

    print(f"💰 Predicted Electricity Price: {round(price_prediction, 2)}")
    print(Electric_price_feature_Imp)

else:
    print("\n❌ Charger Status: DOWN (Price not calculated)")