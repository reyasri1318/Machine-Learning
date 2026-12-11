from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
digits = load_digits()
plt.gray()
for i in range(5):
    plt.matshow(digits.images[i])
    # plt.show()

# dir(digits)


model = LogisticRegression(max_iter=2000)


X_train, X_test, y_train, y_test = train_test_split(digits.data,digits.target, test_size=0.2,random_state=42)

model.fit(X_train, y_train)
res=model.score(X_test, y_test)
print(res)

data=model.predict(digits.data[0:5])
print(data)

y_predicted = model.predict(X_test)
print(y_predicted)

cm = confusion_matrix(y_test, y_predicted)
print(cm)



