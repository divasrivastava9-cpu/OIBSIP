import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

np.random.seed(42)
n = 200
year = np.random.randint(2010, 2023, n)
km = np.random.randint(5000, 150000, n)
engine = np.random.randint(800, 2500, n)
power = np.random.randint(50, 200, n)
price = (year-2010)*0.5 - km*0.00002 + engine*0.002 + power*0.02 + np.random.normal(0,1,n)
price = np.abs(price)*100000 + 200000
df = pd.DataFrame({'Year':year,'Km_Driven':km,'Engine':engine,'Power':power,'Price':price})
print(df.head())

plt.figure(figsize=(7,5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap - Car Price')
plt.show()

X = df[['Year','Km_Driven','Engine','Power']]
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
pred1 = lr.predict(X_test)
print("Linear Regression R2:", r2_score(y_test, pred1))
print("Linear Regression MAE:", mean_absolute_error(y_test, pred1))

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred2 = rf.predict(X_test)
print("Random Forest R2:", r2_score(y_test, pred2))
print("Random Forest MAE:", mean_absolute_error(y_test, pred2))

plt.figure(figsize=(8,5))
plt.scatter(y_test, pred2, color='green')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted - Random Forest')
plt.show()

plt.figure(figsize=(7,4))
plt.bar(X.columns, rf.feature_importances_, color='orange')
plt.title('Feature Importance')
plt.show()

print("Task 3 Done - Diva Srivastava")