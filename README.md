# Neural Network from Scratch in Python

This project implements a fully functional **feedforward neural network** from scratch using Python, without relying on deep learning libraries.  
It is designed to train on the **MNIST dataset**, handling input, hidden, and output layers with manual forward and backward propagation.  
The network supports **custom activation functions**, learning rate adjustments, and batch-wise training for experimentation and learning purposes.

## Project Structure

- `NeuralNetwork.py` – Main class implementing the neural network architecture and training routines.  
- `InputLayer.py` – Handles input layer operations and forward propagation of input features.  
- `HiddenLayer.py` – Handles hidden layer computations, activation functions, and backpropagation.  
- `OutputLayer.py` – Handles output layer computations, activation, and loss calculation.  
- `ActivationFunctions.py` – Contains all activation functions and their derivatives used by the network.  
- `main.py` – Script to load MNIST data, create the network, and train/test the model.  
- `mnist_train.csv`, `mnist_test.csv` – MNIST dataset files used for training and testing the network.  

## Features

- Manual **forward propagation** and **backpropagation** for **input, hidden, and output layers**.  
- Works with **MNIST dataset** to classify handwritten digits, with dataset uploaded in the repository.  
- Implements **learning rate adjustment** and supports **custom layer architectures**.  
