import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
dataset=pd.read_csv("Spam - Sheet1 (2).csv", sep=';')
x=dataset[['d', 'u', 'f']]
y=dataset[['spam']]
X_train, X_test, y_train, y_test=train_test_split(x, y, test_size=0.30, random_state=100)
bayes=GaussianNB()
bayes.fit(X_train, y_train)
y_pred=bayes.predict(X_test)
accuracy=accuracy_score(y_test, y_pred)
print(accuracy)
data=pd.DataFrame({'D': [1], 'U': [0], 'F': [0]})
pred=bayes.predict(data)
print(pred)

