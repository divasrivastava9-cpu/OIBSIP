import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

states = ['UP','Maharashtra','Bihar','Bengal','MP','Tamil Nadu','Rajasthan','Karnataka','Gujarat','AP']
rates = [12.5,8.2,15.4,10.1,9.8,7.5,11.2,6.8,5.5,9.1]
regions = ['North','West','East','East','Central','South','North','South','West','South']

df = pd.DataFrame({'States':states,'Rate':rates,'Region':regions})
print(df)

plt.figure(figsize=(8,5))
sns.barplot(x='Region',y='Rate',data=df)
plt.title('Unemployment Rate by Region')
plt.show()

plt.figure(figsize=(10,5))
plt.bar(states,rates,color='red')
plt.title('Unemployment Rate by State')
plt.xticks(rotation=45)
plt.show()

print("Task 2 Done - Diva Srivastava")