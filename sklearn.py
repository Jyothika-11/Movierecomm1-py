from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
#load the iris dataset
data=load_iris()
x_train, x_test, y_train, y_test=train_test_split(data.data, data.target, test_size=0.25,random_state=42)

#create kneighbours classifier model
knn_model=KNeighborsClassifier(n_neighbors=3)

#train the model in training data set
knn_model.fit(x_train, y_train)

#make predictions on the testing side
y_pred=knn_model.predict(x_test)

#evaluate accuracy of the model
accuracy=accuracy_score(y_test, y_pred)
print(f"Accuracy:{accuracy}")
