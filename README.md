# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Detect File Encoding: Use chardet to determine the dataset's encoding.

Load Data: Read the dataset with pandas.read_csv using the detected encoding.

Inspect Data: Check dataset structure with .info() and missing values with .isnull().sum().

Split Data: Extract text (x) and labels (y) and split into training and test sets using train_test_split.

Convert Text to Numerical Data: Use CountVectorizer to transform text into a sparse matrix.

Train SVM Model: Fit an SVC model on the training data.

Predict Labels: Predict test labels using the trained SVM model.

Evaluate Model: Calculate and display accuracy with metrics.accuracy_score.


## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: M.Someshvaran
RegisterNumber:  212225230270
*/

import chardet
file='spam.csv'
with open(file, 'rb') as rawdata:
    result = chardet.detect (rawdata.read(100000))
result
import pandas as pd
data=pd.read_csv('spam.csv', encoding='Windows-1252')
data.info()
data.isnull().sum()
x=data["v1"].values
y=data["v2"].values
from sklearn.model_selection import train_test_split
x_train, x_test, y_train,y_test=train_test_split(x,y,test_size=0.2, random_state=0)
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()
x_train=cv.fit_transform(x_train)
x_test=cv.transform(x_test)
from sklearn.svm import SVC
svc=SVC()
svc.fit(x_train, y_train)
y_pred=svc.predict(x_test)
y_pred
from sklearn import metrics
accuracy=metrics.accuracy_score(y_test,y_pred)
accuracy


```

## Output:
<img width="882" height="180" alt="image" src="https://github.com/user-attachments/assets/7d8daea9-1d63-4d17-a8ed-4593f73a6f35" />

<img width="895" height="242" alt="image" src="https://github.com/user-attachments/assets/fd999f17-4dd8-434f-9147-d3103bb5a553" />

<img width="497" height="285" alt="image" src="https://github.com/user-attachments/assets/40c83b0a-140b-4884-83dd-92b1123f8878" />

<img width="257" height="150" alt="image" src="https://github.com/user-attachments/assets/4c2864f6-ed7e-4bc2-a152-e0e8c8e54715" />

<img width="802" height="87" alt="image" src="https://github.com/user-attachments/assets/62acfa32-eb9d-4248-bfe8-a4549353f11a" />


## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
