#Execte this code as Blocks of code which seperated using NewLine. Use JupyterNB or Collab like cell based IDEs. 


###import required libraries:
import pandas as pd

###loda dataset:
data = pd.read_csv("Your_Samle_CSV_dataset") #EX: /data.csv  --->(Dataset Path)

### EDA Process
data.head(10)

#Get statistical information about the Dataset
data.describe()

#Check for Null values:
data.isnull().sum()

#Check the shape of data:
data.shape

###X and Y classification: (independent and dependent)
X = data.drop('diagnosis',axis=1)
Y = data['diagnosis']

#Check the shape of X & Y:
X.shape#Check the Shape of the splited data
x_train.shape
Y.shape

###Train Test spliting:
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size = 0.20)

#Check the Shape of the splited data
x_train.shape
y_train.shape
x_test.shape
y_test.shape

###Pass the data to algorithm:
from sklearn.tree import DecisionTreeClassifier
dtc = DecisionTreeClassifier()

#Trains the algo:
dtc.fit(x_train,y_train)

#Make prediction using Test_data:
y_predict = dtc.predict(x_test)

### Model Validation:

#Compare the Predict and orginal results:
from sklearn.metrics import accuracy_score,confusion_matrix

#Accuracy Score:
Score = accuracy_score(y_test,y_predict) #Output : 0.956140350877193

#Matrix:
Matrix = confusion_matrix(y_test,y_predict)

