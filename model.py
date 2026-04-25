import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression



df=pd.read_csv('dataset.csv')

df.info()
df.describe()
df.isnull().sum()
print(df['Brand'].value_counts())


print(df['Fuel_Type'].unique())
print(df['Transmission'].unique())
print(df['Tuning_Stage'].unique())
print(df['Suspension_Modification'].unique())
print(df['Exhaust_Type'].unique())
print(df['ECU_Remap'].unique())


df['Fuel_Type'] = df['Fuel_Type'].map({'Diesel': 1 ,'Petrol': 2,'CNG': 3})

df['Transmission'] = df['Transmission'].map({'Manual': 1 ,'Automatic': 2 })

df['Tuning_Stage'] = df['Tuning_Stage'].map({'Stage 1': 1 ,'Stage 2': 2,'Stage 3': 3,'Stock': 4})

df['Exhaust_Type'] = df['Exhaust_Type'].map({'Performance': 1 ,'Stock': 2,'Custom': 3})

df['Suspension_Modification'] = df['Suspension_Modification'].map({'Lowered': 1 ,'Sport': 2,'Stock': 3})

df['ECU_Remap'] = df['ECU_Remap'].map({'Yes': 1 ,'No': 0 })

car_to_int = {car: index for index, car in enumerate(df['Brand'].unique())}
df['Brand'] = df['Brand'].map(car_to_int)

cmodel_to_int = {car1: index for index, car1 in enumerate(df['Model'].unique())}
df['Model'] = df['Model'].map(cmodel_to_int)


cdf = df[['Brand','Model','Manufacturing_Year','Kilometers_Driven','Fuel_Type','Transmission','Tuning_Stage','ECU_Remap','Exhaust_Type','Suspension_Modification','Estimated_Price_INR']]


x = cdf.iloc[:, :10]
y = cdf.iloc[:, -1]

from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error, mean_absolute_percentage_error



from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)          


from xgboost import XGBRegressor
xgboostmodel = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgboostmodel.fit(x,y)
xgboostmodelacc = xgboostmodel.score(x,y)

y_pred1 = xgboostmodel.predict(X_test)
xgboostmse = mean_squared_error(y_test, y_pred1)
xgboostr2 = r2_score(y_test, y_pred1)
xgboostmae= mean_absolute_error(y_test, y_pred1)
xgboostmape = mean_absolute_percentage_error(y_test, y_pred1)


from catboost import CatBoostRegressor
cmodel = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    verbose=200
)

cmodel.fit(x,y)
CatBoostacc=round(cmodel.score(x,y), 4)

y_pred = cmodel.predict([[0,0,2012,74710,2,2,2,1,1,1]])
y_pred = cmodel.predict([[1,1,2016,174762,1,2,1,1,2,2]])
print(y_pred)


y_pred2 = cmodel.predict(X_test)
cmodelmse = mean_squared_error(y_test, y_pred2)
cmodelr2 = r2_score(y_test, y_pred2)
cmodelmae= mean_absolute_error(y_test, y_pred2)
cmodelmape = mean_absolute_percentage_error(y_test, y_pred2)

linearRegression = LinearRegression()
linearRegression.fit(x, y)
lracc = linearRegression.score(x,y)



from sklearn.ensemble import RandomForestRegressor
rf_reg = RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    random_state=42
)
rf_reg.fit(x,y)
RandomForestRegressoracc=round(rf_reg.score(x,y), 4)

y_pred3 = rf_reg.predict(X_test)
rf_regmse = mean_squared_error(y_test, y_pred3)
rf_regr2 = r2_score(y_test, y_pred3)
rf_regmae= mean_absolute_error(y_test, y_pred3)
rf_regmape = mean_absolute_percentage_error(y_test, y_pred3)



from sklearn.tree import DecisionTreeRegressor
model = DecisionTreeRegressor(random_state=44)
model.fit(x, y)
#predictions = model.predict([[0,0,2010,72000,1,1,1,26.6,998.0,58.16,5.0]])

round(linearRegression.score(x,y), 4)
DecisionTreeRegressoracc=round(model.score(x,y), 4)

y_pred4 = model.predict(X_test)
modelmse = mean_squared_error(y_test, y_pred4)
modelr2 = r2_score(y_test, y_pred4)
modelmae= mean_absolute_error(y_test, y_pred4)
modelmape = mean_absolute_percentage_error(y_test, y_pred4)




data = {
        'XGBRegressor':xgboostmodelacc*100,
        'CatBoostClassifier':CatBoostacc*100,
        'RandomForestRegressor':RandomForestRegressoracc*100,
        'DecisionTreeRegressor':DecisionTreeRegressoracc*100,
        }
courses = list(data.keys())
values = list(data.values())
  
fig = plt.figure(figsize = (20, 10))


colors = ['#1f77b4', '#ff972a', '#a3e762', '#66ac21', '#ad3e39',
          '#6120a8', '#3a7b9f', '#7f7f7f', '#bcbd22', '#b202be']
 
# creating the bar plot
plt.bar(courses, values, color=colors, 
        width = 0.4)

plt.xticks(rotation=30, ha='right') 
plt.xlabel("Algorithm")
plt.ylabel("Accuracy")
plt.title("Accuracy of Algorithms")
plt.show()

print(xgboostmse)
print(cmodelmse)
print(rf_regmse)
print(modelmse)

data = {
        'XGBRegressor':xgboostmse*100,
        'CatBoostClassifier':cmodelmse*100,
        'RandomForestRegressor':rf_regmse*100,
        'DecisionTreeRegressor':modelmse*100,
        }
courses = list(data.keys())
values = list(data.values())
  
fig = plt.figure(figsize = (20, 10))


colors = ['#1f77b4', '#ff972a', '#a3e762', '#66ac21', '#ad3e39',
          '#6120a8', '#3a7b9f', '#7f7f7f', '#bcbd22', '#b202be']
 
# creating the bar plot
plt.bar(courses, values, color=colors, 
        width = 0.4)

plt.xticks(rotation=30, ha='right') 
plt.xlabel("Algorithm")
plt.ylabel("SME")
plt.title("SME of Algorithms")
plt.show()



data = {
        'XGBRegressor':xgboostr2,
        'CatBoostClassifier':cmodelr2,
        'RandomForestRegressor':cmodelr2,
        'DecisionTreeRegressor':modelr2,
        }
courses = list(data.keys())
values = list(data.values())
  
fig = plt.figure(figsize = (20, 10))


colors = ['#1f77b4', '#ff972a', '#a3e762', '#66ac21', '#ad3e39',
          '#6120a8', '#3a7b9f', '#7f7f7f', '#bcbd22', '#b202be']
 
# creating the bar plot
plt.bar(courses, values, color=colors, 
        width = 0.4)

plt.xticks(rotation=30, ha='right') 
plt.xlabel("Algorithm")
plt.ylabel("r2 score")
plt.title("r2 score of Algorithms")
plt.show()


data = {
        'XGBRegressor':xgboostmae,
        'CatBoostClassifier':cmodelmae,
        'RandomForestRegressor':cmodelmae,
        'DecisionTreeRegressor':modelmae,
        }
courses = list(data.keys())
values = list(data.values())
  
fig = plt.figure(figsize = (20, 10))


colors = ['#1f77b4', '#ff972a', '#a3e762', '#66ac21', '#ad3e39',
          '#6120a8', '#3a7b9f', '#7f7f7f', '#bcbd22', '#b202be']
 
# creating the bar plot
plt.bar(courses, values, color=colors, 
        width = 0.4)

plt.xticks(rotation=30, ha='right') 
plt.xlabel("Algorithm")
plt.ylabel("mae score")
plt.title("mae score of Algorithms")
plt.show()

data = {
        'XGBRegressor':xgboostmape,
        'CatBoostClassifier':cmodelmape,
        'RandomForestRegressor':cmodelmape,
        'DecisionTreeRegressor':modelmape,
        }
courses = list(data.keys())
values = list(data.values())
  
fig = plt.figure(figsize = (20, 10))


colors = ['#1f77b4', '#ff972a', '#a3e762', '#66ac21', '#ad3e39',
          '#6120a8', '#3a7b9f', '#7f7f7f', '#bcbd22', '#b202be']
 
# creating the bar plot
plt.bar(courses, values, color=colors, 
        width = 0.4)

plt.xticks(rotation=30, ha='right') 
plt.xlabel("Algorithm")
plt.ylabel("mape score")
plt.title("mape score of Algorithms")
plt.show()


file=open('my_model.pkl','wb')
pickle.dump(cmodel,file,protocol=3)
