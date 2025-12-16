from ActivationFunctions import *
import math
import random
import numpy as np

class InputLayer:
    def __init__(self, nodes):
        self.nodes = nodes
        self.output = None

    def ForwardPropagation(self, x):
        self.output = x
        return x