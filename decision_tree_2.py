#-------------------------------------------------------------------------
# AUTHOR: Wesley Trinh
# FILENAME: decision_tree_2
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #2
# TIME SPENT: 3 hrs
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []
    

    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    dbTraining = pd.read_csv(ds, skiprows=1)

    #Transform the original categorical training features to numbers and add to the 4D array X.
    #For instance Young = 1, Prepresbyopic = 2, Presbyopic = 3, X = [[1, 1, 1, 1], [2, 2, 2, 2], ...]]
    #--> add your Python code here

    Age = {"Young": 0, "Presbyopic": 1, "Prepresbyopic": 2}
    Spectacle_Prescription = {"Myope": 0, "Hypermetrope": 1}
    Astigmatism = {"Yes": 0, "No": 1}
    Tear_Production_Rate = {"Reduced": 0, "Normal": 1}
    Lenses = {"Yes": 0, "No": 1}

    #Transform the original categorical training classes to numbers and add to the vector Y.
    #For instance Yes = 1 and No = 2, Y = [1, 1, 2, 2, ...]
    #--> add your Python code here

    for _,row in dbTraining.iterrows():
        data = [
            Age[row[0]], 
            Spectacle_Prescription[row[1]],
            Astigmatism[row[2]],
            Tear_Production_Rate[row[3]]
        ]
        X.append(data)
        Y.append(Lenses[row[4]])

    accuracies = []
   
    #Loop your training and test tasks 10 times here
    for i in range (10):

       # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
       # --> addd your Python code here
       # clf =
        clf = tree.DecisionTreeClassifier(criterion="entropy", max_depth= 5)
        clf = clf.fit(X,Y)

       #Read the test data and add this data to dbTest
       #--> add your Python code here
        correct = 0    
        for data in dbTest:
           #Transform the features of the test instances to numbers following the same strategy done during training,
           #and then use the decision tree to make the class prediction. For instance: class_predicted = clf.predict([[3, 1, 2, 1]])[0]
           #where [0] is used to get an integer as the predicted class label so that you can compare it with the true label
           #--> add your Python code here
            test_data = [[
                Age[data[0]],
                Spectacle_Prescription[data[1]],
                Astigmatism[data[2]],
                Tear_Production_Rate[data[3]]
            ]]
            class_predicted = clf.predict(test_data)[0]

           #Compare the prediction with the true label (located at data[4]) of the test instance to start calculating the accuracy.
           #--> add your Python code here
            
            if class_predicted == Lenses[data[4]]:
                correct += 1
                
        accuracy = correct / len(dbTest)
        accuracies.append(accuracy)

    #Find the average of this model during the 10 runs (training and test set)
    #--> add your Python code here
    avg_accuracy = sum(accuracies) / len(accuracies)


    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    #--> add your Python code here
    print(f"Final accuracy when training on {ds}: {avg_accuracy}")





