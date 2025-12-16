from ActivationFunctions import *
import math
import random
import numpy as np

class HiddenLayer:
    def __init__(self, nodes, ActivationFunction, ActivationDerivative, PreviousLayerNodes):
        self.nodes = nodes
        self.ActivationFunction = ActivationFunction
        self.ActivationDerivative = ActivationDerivative
        self.FanIn = PreviousLayerNodes

        self.weights = []
        self.bias = []

        i = 0
        j = 0

        low = 0
        high = math.sqrt(2 / self.FanIn)

        while i < self.nodes:
            wt = []
            while j < self.FanIn:
                wt.append(random.uniform(low, high))
                j += 1
            
            self.weights.append(wt)
            i += 1
            j = 0

        j = 0
        while j < self.nodes:
            self.bias.append(random.uniform(low, high))
            j += 1

        # stored for backprop later
        self.last_input = None
        self.last_output = None

    def ForwardPropagation(self, InVector):
        self.last_input = InVector
        OutputVector = []

        i = 0
        while i < self.nodes:
            OutputValNode = self.bias[i]   # bias added once

            for j in range(self.FanIn):
                OutputValNode += InVector[j] * self.weights[i][j]

            OutputValNode = self.ActivationFunction(OutputValNode)
            OutputVector.append(OutputValNode)

            i += 1
        
        self.last_output = OutputVector
        return OutputVector

    def BackPropagation(self, next_deltas, next_weights, learning_rate):
        deltas = [0] * self.nodes

        for i in range(self.nodes):
            error = 0
            for k in range(len(next_deltas)):
                error += next_deltas[k] * next_weights[k][i]

            delta = error * self.ActivationDerivative(self.last_output[i])

            deltas[i] = delta

            # update weights
            for j in range(self.FanIn):
                self.weights[i][j] -= learning_rate * delta * self.last_input[j]

            # update bias
            self.bias[i] -= learning_rate * delta

        return deltas
