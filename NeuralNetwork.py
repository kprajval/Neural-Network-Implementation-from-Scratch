from ActivationFunctions import *
from InputLayer import *
from HiddenLayer import *
from OutputLayer import *

class NeuralNetwork:
    def __init__(self, learningRate):
        self.LayerArch = []
        self.InputLayerExistence = False
        self.OutputLayerExistence = False
        self.LR = learningRate

    def add(self, layer):
        if isinstance(layer, InputLayer) and not self.InputLayerExistence:
            self.LayerArch.append(layer)
            self.InputLayerExistence = True

        elif isinstance(layer, OutputLayer) and not self.OutputLayerExistence:
            self.LayerArch.append(layer)
            self.OutputLayerExistence = True

        elif isinstance(layer, HiddenLayer):
            self.LayerArch.append(layer)

        else:
            raise Exception("Invalid layer or duplicate Input/Output layer")
        
    def Training(self, InData, OutData, epochs, batch_size=128):
        print("Training Started")

        n_samples = len(InData)
        num_outputs = OutData.shape[1]

        for epoch in range(1, epochs + 1):
            total_loss = 0.0

            for start in range(0, n_samples, batch_size):
                end = start + batch_size

                X_batch = InData.iloc[start:end]
                y_batch = OutData.iloc[start:end]

                for i in range(len(X_batch)):
                    x = X_batch.iloc[i].values
                    y = y_batch.iloc[i].values

                    # ---------- Forward ----------
                    InVector = x
                    for layer in self.LayerArch:
                        OutVector = layer.ForwardPropagation(InVector)
                        InVector = OutVector

                    # ---------- Loss ----------
                    lossGrad = []
                    for y_pred, y_actual in zip(InVector, y):
                        total_loss += (y_actual - y_pred) ** 2
                        lossGrad.append(2 * (y_pred - y_actual))

                    # ---------- Backward ----------
                    last_layer = self.LayerArch[-1]
                    deltas = last_layer.BackPropagation(lossGrad, self.LR)

                    for l in range(len(self.LayerArch) - 2, 0, -1):
                        layer = self.LayerArch[l]
                        next_layer = self.LayerArch[l + 1]

                        deltas = layer.BackPropagation(
                            deltas,
                            next_layer.weights,
                            self.LR
                        )

            avg_loss = total_loss / (n_samples * num_outputs)
            print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss}")



    def Testing(self, InData, OutData):
        n_samples = len(InData)
        correct_pred = 0
        num_classes = len(OutData[0])

        confusion_matrix = [[0 for _ in range(num_classes)]
                            for _ in range(num_classes)]

        for i in range(n_samples):
            x = InData.iloc[i].values
            y = OutData.iloc[i].values

            InVector = x
            for layer in self.LayerArch:
                OutVector = layer.ForwardPropagation(InVector)
                InVector = OutVector

            y_pred = 0
            max_prob = OutVector[0]
            for j in range(1, len(OutVector)):
                if OutVector[j] > max_prob:
                    max_prob = OutVector[j]
                    y_pred = j

            y_actual = 0
            for j in range(len(y)):
                if y[j] == 1:
                    y_actual = j
                    break

            confusion_matrix[y_actual][y_pred] += 1

            if y_actual == y_pred:
                correct_pred += 1

        accuracy = correct_pred / n_samples

        print("\nAccuracy:", accuracy)
        print("\nConfusion Matrix (Actual x Predicted):")
        for i, row in enumerate(confusion_matrix):
            print(f"{i}: {row}")