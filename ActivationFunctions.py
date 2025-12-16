import math

class ActivationFunctions:
    @staticmethod
    def binaryStep(x):
        return 1 if x >= 0 else 0
    
    @staticmethod
    def linear(x):
        return x
    
    @staticmethod
    def sigmoid(x):
        if x >= 0:
            z = math.exp(-x)
            return 1 / (1 + z)
        else:
            z = math.exp(x)
            return z / (1 + z)
    
    @staticmethod
    def tanh(x):
        import math
        return math.tanh(x)
    
    @staticmethod
    def relu(x):
        return max(0, x)
    
    @staticmethod
    def leakyRelu(x, alpha=0.01):
        return x if x >= 0 else alpha * x
    
    @staticmethod
    def softmax(x):
        import math
        exps = [math.exp(i) for i in x]
        sum_exps = sum(exps)
        return [j / sum_exps for j in exps]
    
    @staticmethod
    def swish(x):
        import math
        return x / (1 + math.exp(-x))
    
    @staticmethod
    def gelu(x):
        import math
        return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * math.pow(x, 3))))
    
    @staticmethod
    def elu(x, alpha=1.0):
        import math
        return x if x >= 0 else alpha * (math.exp(x) - 1)
    
    @staticmethod
    def relu_derivative(x):
        return 1 if x > 0 else 0

    @staticmethod
    def sigmoid_derivative_from_output(out):
        return out * (1 - out)

