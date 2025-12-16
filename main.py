import pandas as pd
import numpy as np

from NeuralNetwork import *
from InputLayer import *
from HiddenLayer import *
from OutputLayer import *
from ActivationFunctions import *

TrainingData = pd.read_csv("mnist_train.csv")

X_Train = TrainingData.drop(columns="label") / 255.0
y_Train = pd.get_dummies(TrainingData["label"]).astype(int)

model = NeuralNetwork(0.08930877502311996)

model.add(InputLayer(784))
model.add(HiddenLayer(512, ActivationFunctions.relu, ActivationFunctions.relu_derivative, 784))
model.add(HiddenLayer(256, ActivationFunctions.relu, ActivationFunctions.relu_derivative, 512))
model.add(HiddenLayer(128, ActivationFunctions.relu, ActivationFunctions.relu_derivative, 256))
model.add(OutputLayer(10, ActivationFunctions.sigmoid,
                      ActivationFunctions.sigmoid_derivative_from_output, 128))

model.Training(X_Train, y_Train, epochs=25, batch_size=512)

TestingData = pd.read_csv("mnist_test.csv")

X_Test = TestingData.drop(columns="label") / 255.0
y_Test = pd.get_dummies(TestingData["label"]).astype(int)

print("\n")

model.Testing(X_Test, y_Test)

