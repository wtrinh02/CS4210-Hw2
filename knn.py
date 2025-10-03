#-------------------------------------------------------------------------
# AUTHOR: Wesley Trinh
# FILENAME: knn.py
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #2
# TIME SPENT: 1 hr 30 min
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())


total_errors = 0
Class = {"ham": 0, "spam": 1}
#Loop your data to allow each instance to be your test set
for i in db:
    
    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    data = [row for row in db if row != i]
    X = [list(map(float, row[:-1])) for row in data]

    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here
    Y = [Class[row[-1]] for row in data]

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here
    testSample = list(map(float,i[:-1]))
    true_label = Class[i[-1]]
    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here
    clf = KNeighborsClassifier(n_neighbors = 1, metric = 'euclidean')
    clf.fit(X,Y)
    

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    #--> add your Python code here
    class_predicted = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    if class_predicted != true_label:
        total_errors += 1

#Print the error rate
#--> add your Python code here
error_rate = total_errors / len(db)
print(f"Error rate is {error_rate}")

