##Problem Statement

##“To build a machine learning system that predicts whether an
##EV charging station is operational (UP/DOWN) based on operational and environmental features,
##and if operational, predicts the expected electricity price.”

##Electricity_Price = charging price/rate offered to the EV user
##-----------------------------------------------------------------------------------------------------------##
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
##import xgboost
##from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, \
##    GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
##from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

df = pd.read_csv(r'C:\Users\ACER\Documents\EV Data\ev_charger_dataset_v2.csv')## read the data
y = df['Status'] ## i took status because as of now problem statement wants us to predict the status
## will add electricity price later to this model
x = df.drop(columns=['Status','Station_ID','Electricity_Price']) ##Station_ID' is just a unique identifier
# and does not contain meaningful patterns useful for prediction, Electricity Price because thats what we are predicting

x_encoded = pd.get_dummies(x) ## like pivot will increase the no of column with true false as of now
##print(x_encoded) ## just scouting
x_encoded_train,x_encoded_test,y_train,y_test = train_test_split(
    x_encoded,y,
    test_size=0.3, # keeping a reasonable portion of data for testing to evaluate model performance
    random_state=42
)

model_status = LogisticRegression(max_iter=2000) ## blank brain ,
# Increasing max_iter = giving model more chances to learn But it does NOT make the model smarter
model_status .fit(x_encoded_train, y_train) ## learning from train data
Predicted_LoggRegg_status = model_status .predict(x_encoded_test) ## based on learning predict ,
# we will compare that with Y test which is ans
print("LogisticRegression: ")
print('Actual',y_test[:10].values)
print('Predicted_LoggRegg',Predicted_LoggRegg_status[:10])
print("Accuracy:", accuracy_score(y_test, Predicted_LoggRegg_status))
## This line is asking out of predicted how much % is correct
print(classification_report(y_test, Predicted_LoggRegg_status))
pred_train_LR = model_status.predict(x_encoded_train)
print("LR Train Accuracy:", accuracy_score(y_train, pred_train_LR))
print("LR Test Accuracy:", accuracy_score(y_test, Predicted_LoggRegg_status))

##Random Forest
model_Random_forest_status  = RandomForestClassifier(random_state=42) ## Regg vs classifier diff in I pad
model_Random_forest_status .fit(x_encoded_train, y_train) ## this is real Learning Stage
pred_randomforest_status = model_Random_forest_status .predict(x_encoded_test)
##print("Random Forest: ")
##print('Actual',y_test[:10].values)
##print('Predicted_LoggRegg',pred_randomforest_status[:10])
##print("Accuracy:", accuracy_score(y_test, pred_randomforest_status))
##print(classification_report(y_test, pred_randomforest_status))
##pred_train_RF = model_Random_forest_status .predict(x_encoded_train)
##print("RF Train Accuracy:", accuracy_score(y_train, pred_train_RF))
##print("RF Test Accuracy:", accuracy_score(y_test, pred_randomforest_status))


##Thoughts :

##“Random Forest achieved perfect accuracy, likely due to its ability to capture rule-based patterns in the dataset.
##but its 100% accurate the model is not learning its memorizing the patterns
##To validate this result, I plan to use Gradient Boosting. If it achieves similar performance,
##it will reinforce that the patterns in the data are strong and consistently learnable across different models.”

model_GB_status  = GradientBoostingClassifier(
    n_estimators = 300, ## no of trees
    learning_rate = 0.05,## How much each tree contributes
    max_depth = 3, ##Tree Complexity
    random_state = 42

)
model_GB_status.fit(x_encoded_train,y_train)
Pred_GB_status = model_GB_status.predict(x_encoded_test)
##print("Gradient Boosting: ")
##print('Actual',y_test[:10].values)
##print('Predicted_GB',Pred_GB_status [:10])
##print("Accuracy:", accuracy_score(y_test, Pred_GB_status))
##print(classification_report(y_test, Pred_GB_status))
##pred_train = model_GB_status .predict(x_encoded_train)
##print("GB Train Accuracy:", accuracy_score(y_train, pred_train))
##print("GB Test Accuracy:", accuracy_score(y_test, Pred_GB_status))


##thoughts :


##“Logistic Regression achieved ~89% accuracy, indicating that the dataset has clear and linearly separable patterns and learning .
##Random Forest and Gradient Boosting both achieved 100% accuracy, suggesting that the underlying relationships in
##the data are strongly rule-based and easily captured by tree-based models. The agreement between these models
##increases confidence that the learned patterns are robust rather than random and they are both 100% which is alarming ”
## so as of now beat model for me is loGg regg!!

##XG Boost
##pip install xgboost
model_XGB_status = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
model_XGB_status.fit(x_encoded_train,y_train)
Pred_XGB_status = model_XGB_status.predict(x_encoded_test)
##print("Xtream Gradient Boosting: ")
##print('Actual',y_test[:10].values)
##print('Predicted_XGB',Pred_XGB_status[:10])
##print("Accuracy:", accuracy_score(y_test, Pred_XGB_status))
##print(classification_report(y_test, Pred_XGB_status))
##pred_train_XGB = model_XGB_status.predict(x_encoded_train)
##print("XGB Train Accuracy:", accuracy_score(y_train, pred_train_XGB))
##print("XGB Test Accuracy:", accuracy_score(y_test, Pred_XGB_status))

##Final Comments - I will move with Logg regression because other models are just 100% they are
# not learning but just by heart the ans


##User input testing
##print("\n--- Enter Charger Details ---")
##city = input("Enter City (Delhi/Mumbai/Bangalore/Chennai/Hyderabad): ")
##charger_type = input("Enter Charger Type (Fast/Slow): ")
##power = float(input("Enter Power (kW): "))
##temperature = float(input("Enter Temperature in °C "))
##traffic = int(input("Enter Traffic Level (1-10): "))
##maintenance = float(input("Enter Maintenance Score (0-1): "))
##last_service = int(input("Days since last service: "))
##sessions = int(input("Sessions count: "))
##charging_time = int(input("Charging time (Minutes): "))
##time_of_day = input("Time of Day (Morning/Afternoon/Evening/Night): ")
##peak_demand = int(input("Peak Demand (0/1): "))
##grid_supply = float(input("Grid Supply (50-100): "))


##convert into data frame :
##user_data = pd.DataFrame({
##    'City': [city],
##    'Charger_Type': [charger_type],
##    'Power_kW': [power],
##    'Temperature': [temperature],
##    'Traffic_Level': [traffic],
##    'Maintenance_Score': [maintenance],
##    'Last_Service_Days': [last_service],
##    'Sessions_Count': [sessions],
##    'Charging_Time': [charging_time],
##    'Time_of_Day': [time_of_day],
##    'Peak_Demand': [peak_demand],
##    'Grid_Supply': [grid_supply]
##})

##User encoding for Model 1 up and down
##user_encoded = pd.get_dummies(user_data)
##user_encoded = user_encoded.reindex(columns=x_encoded.columns, fill_value=0)
##status_prediction = model_status.predict(user_encoded) ## Logg regresssion
##if status_prediction[0] == 1:
##    print("\nCharger Status: UP")
##else:
##    print("\n❌ Charger Status: DOWN")
##Feature Imm
importance_Logg_regg = np.abs(model_status.coef_[0])  # absolute values
feature_name_Logg_regg = x_encoded.columns

feature_importance_df_Logg_regg = pd.DataFrame({
    'Feature': feature_name_Logg_regg,
    'Importance': importance_Logg_regg
}).sort_values(by='Importance', ascending=False)

##print('Feature Importance for Charger Status:')
##print(feature_importance_df_Logg_regg.head(10))
EV_Status_Features = feature_importance_df_Logg_regg.head(10)

##brief -
##Takes user input
##Predicts → UP / DOWN
##Uses → model_xgb_status