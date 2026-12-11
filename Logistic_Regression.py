import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from warnings import filterwarnings
filterwarnings("ignore")

df=pd.read_csv(r"C:\Users\Administrator\Pictures\insurance_data.csv")
# print(df)

X=df[["age"]]
y=df["bought_insurance"]

(X_train,X_test,y_train,y_test)=train_test_split(X,y,test_size=0.8,random_state=42)

# print(X_train)
# print(X_test)
# print(y_train)
# print(y_test)

model=LogisticRegression()
model.fit(X_train,y_train)
# res=model.predict(X_test)
res=model.predict([[19]])
print(model.score(X_test,y_test))
print(model.coef_)
print(model.intercept_)
print(res)




