#-------------------------------------------------------------------------
# AUTHOR: Wesley Trinh
# FILENAME: navie_bayes
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hr 30 min
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []



#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
outlook = {"Sunny": 0, "Overcast": 1, "Rain": 2}
temperature = {"Cool": 0, "Mild": 1, "Hot": 2}
humidity = {"High": 0, "Normal": 1}
wind = {"Weak" : 0, "Strong": 1}
playTennis = {"Yes": 0, "No": 1}
tennisPrediction={0: "Yes", 1:"NO"}
X = []
Y= []

for row in dbTraining:
    instance = [
        outlook[row[1]],
        temperature[row[2]],
        humidity[row[3]],
        wind[row[4]]
    ]
    X.append(instance)
    Y.append(playTennis[row[5]])


#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB()
clf = clf.fit(X,Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header os the solution
#--> add your Python code here
print("Day \t Outlook\t Temperature\t Humidity\t Wind\t PlayTennis\t Confidence")
for row in dbTest:
    features = [
        outlook[row[1]],
        temperature[row[2]],
        humidity[row[3]],
        wind[row[4]]
    ]

    probs = clf.predict_proba([features])[0]
    prediction = clf.predict([features])[0]
    confidence = probs[prediction]


    if confidence >= 0.75:
        print(f"{row[0]} \t {row[1]} \t {row[2]} \t {row[3]} \t {row[4]} \t {tennisPrediction[prediction]} \t {confidence:.2f}")