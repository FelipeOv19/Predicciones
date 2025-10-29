import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib


insurance_df = pd.read_csv('data/insurance.csv')


X_insurance = insurance_df[['age', 'bmi', 'children', 'smoker', 'region']]
y_insurance = insurance_df['charges']


X_insurance = pd.get_dummies(X_insurance, drop_first=True)


model_columns = X_insurance.columns.tolist()
joblib.dump(model_columns, 'model_columns.joblib') 

X_train, X_test, y_train, y_test = train_test_split(X_insurance, y_insurance, test_size=0.2, random_state=42)
ins_model = LinearRegression()
ins_model.fit(X_train, y_train)


y_pred_insurance = ins_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred_insurance)
print(f'Mean Squared Error (Seguro Médico): {mse}')


joblib.dump(ins_model, 'insurance_model.joblib')
