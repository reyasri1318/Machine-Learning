import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn import tree
from warnings import filterwarnings
filterwarnings("ignore")

path=r"C:\Users\Administrator\Documents\decision_tree\9_decision_tree\salaries.csv"

df=pd.read_csv(path)
print(df.head(5))

X=df.drop(columns=['salary_more_then_100k'])
# print(X.head(5))

y=df['salary_more_then_100k']
# print(y.head(5))

X['company_n']=LabelEncoder().fit_transform(X['company'])
print(X['company_n'])
X['job_n']=LabelEncoder().fit_transform(X['job'])
print(X['job_n'])
X['degree_n']=LabelEncoder().fit_transform(X['degree'])
print(X['degree_n'])

new_X = X.drop(['company','job','degree'],axis='columns')
print(new_X)


model=tree.DecisionTreeClassifier()

model.fit(new_X,y)

res=model.predict([[1,1,0]])
print(res)
