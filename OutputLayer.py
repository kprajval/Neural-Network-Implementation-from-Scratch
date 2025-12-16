from ActivationFunctions import *
import math
import random
import numpy as np

class OutputLayer:
    def __init__(self, nodes, ActivationFunction, ActivationDerivative, PreviousLayerNodes):
        self.nodes = nodes
        self.ActivationFunction = ActivationFunction
        self.ActivationDerivative = ActivationDerivative
        self.FanIn = PreviousLayerNodes

        self.weights = []
        self.bias = []

        i = 0
        j = 0

        limit = math.sqrt(1 / self.FanIn)

        while i < self.nodes:
            wt = []
            while j < self.FanIn:
                wt.append(random.uniform(-limit, limit))
                j += 1
            
            self.weights.append(wt)
            i += 1
            j = 0

        j = 0
        while j < self.nodes:
            self.bias.append(random.uniform(-limit, limit))
            j += 1

    def ForwardPropagation(self, InVector):
        self.last_input = InVector
        OutputVector = []

        i = 0
        while i < self.nodes:
            OutputValNode = self.bias[i]

            for j in range(self.FanIn):
                OutputValNode += InVector[j] * self.weights[i][j]

            OutputValNode = self.ActivationFunction(OutputValNode)
            OutputVector.append(OutputValNode)

            i += 1
        
        self.last_output = OutputVector
        return OutputVector

    def BackPropagation(self, loss_grad, learning_rate):
        deltas = [0] * self.nodes

        # compute delta for output layer
        for i in range(self.nodes):
            delta = loss_grad[i] * self.ActivationDerivative(self.last_output[i])
            
            deltas[i] = delta

            # update weights
            for j in range(self.FanIn):
                self.weights[i][j] -= learning_rate * delta * self.last_input[j]

            # update bias
            self.bias[i] -= learning_rate * delta

        return deltas
