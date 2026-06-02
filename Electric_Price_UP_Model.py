import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

##Electricity_Price
df = pd.read_csv(r'C:\Users\ACER\Documents\EV Data\ev_charger_dataset_v2.csv')  ## read the data
df_operational = df[df['Status'] == 1]
y_price = df_operational['Electricity_Price']
x_price = df_operational.drop(columns=['Electricity_Price', 'Status', 'Station_ID'])
x_price_encoded = pd.get_dummies(x_price)
x_price_encoded_train, x_price_encoded_test, y_price_train, y_price_test = train_test_split(
    x_price_encoded, y_price,
    test_size=0.3,
    random_state=42
)
model_electric = LinearRegression()
model_electric.fit(x_price_encoded_train, y_price_train)
predicted_Linnregg = model_electric.predict(x_price_encoded_test)
##print('Actual:',y_price_test[:10].values)
##print('Predicted_LinnRegg : ',predicted_Linnregg[:10])
R2_Linnregg = r2_score(y_price_test, predicted_Linnregg)
MSE_Linnregg = mean_squared_error(y_price_test, predicted_Linnregg)
RMSE_Linnregg = np.sqrt(MSE_Linnregg)
##print("R2_Linnregg",R2_Linnregg)
##print("MSE_Linnregg",MSE_Linnregg)
##print("RMSE_Linnregg",RMSE_Linnregg)
##Linn regression Train vs Test:
pred_train_LR = model_electric.predict(x_price_encoded_train)
##print("LR Train R2:", r2_score(y_price_train, pred_train_LR))
##print("LR Test R2:", r2_score(y_price_test,predicted_Linnregg))

##random Forest:
model_Random_forest = RandomForestRegressor(random_state=42, n_estimators=500)
model_Random_forest.fit(x_price_encoded_train, y_price_train)
pred_randomforest = model_Random_forest.predict(x_price_encoded_test)
##print('Actual:',y_price_test[:10].values)
##print('Predicted_Random_forest : ',pred_randomforest[:10])
R2_Random_forest = r2_score(y_price_test, pred_randomforest)
MSE_Random_forest = mean_squared_error(y_price_test, pred_randomforest)
RMSE_Random_forest = np.sqrt(MSE_Random_forest)
##print('R2_Random_forest',R2_Random_forest)
##print('MSE_Random_forest',MSE_Random_forest)
##print('RMSE_Random_forest',RMSE_Random_forest)

##Random Forst Train vs Test:
pred_train_RF = model_Random_forest.predict(x_price_encoded_train)
##print("RF Train R2:", r2_score(y_price_train, pred_train_RF))
##print("RF Test R2:", r2_score(y_price_test,pred_randomforest))


##Gardient boosting
model_GB = GradientBoostingRegressor(
    n_estimators=300,  ## no of trees
    learning_rate=0.05,  ## How much each tree contributes
    max_depth=3,  ##Tree Complexity
    random_state=42

)
model_GB.fit(x_price_encoded_train, y_price_train)
Pred_GB = model_GB.predict(x_price_encoded_test)
##print('Actual:',y_price_test[:10].values)
##print('Predicted_GB',Pred_GB[:10])
R2_GB = r2_score(y_price_test, Pred_GB)
MSE_GB = mean_squared_error(y_price_test, Pred_GB)
RMSE_GB = np.sqrt(MSE_GB)
##print('R2_GB',R2_GB)
##print('RMSE_GB',RMSE_GB)

##Gradient Boosting  Train vs Test:
pred_train_GB = model_GB.predict(x_price_encoded_train)
##print("GB Train R2:", r2_score(y_price_train, pred_train_GB))
##print("GB Test R2:", r2_score(y_price_test,Pred_GB))

##XGboost:
model_XGB = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
model_XGB.fit(x_price_encoded_train, y_price_train)
Pred_XGB = model_XGB.predict(x_price_encoded_test)
##print('Actual:',y_price_test[:10].values)
##print('Predicted_XGB',Pred_XGB[:10])
R2_XGB = r2_score(y_price_test, Pred_XGB)
MSE_XGB = mean_squared_error(y_price_test, Pred_XGB)
RMSE_XGB = np.sqrt(MSE_XGB)
##print('R2_XGB ',R2_XGB )
##print('RMSE_XGB',RMSE_XGB)
##Gradient Boosting  Train vs Test:
pred_train_XGB = model_XGB.predict(x_price_encoded_train)
##print("XGB Train R2:", r2_score(y_price_train, pred_train_XGB))
##print("XGB Test R2:", r2_score(y_price_test,Pred_XGB))

##Feature impp
importance = np.abs(model_electric.coef_)
feature_names = x_price_encoded.columns

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
}).sort_values(by='Importance', ascending=False)

Electric_price_feature_Imp = feature_importance_df.head(10)



##Conclusion

##("Linear Regression performed best on this dataset because the underlying patterns"
## " are linear and synthetic. Tree based models like Random Forest, Gradient Boosting "
## "and XGBoost overfit due to the clean nature of the data. In real world scenarios with "
## "complex non-linear relationships and noisy data, tree based models would likely outperform Linear Regression.")

##Final Comments - I will move with Linn regression


##brief:
##Trains price models
##Finds best → Linear Regression ✅
##Can predict price ✅



