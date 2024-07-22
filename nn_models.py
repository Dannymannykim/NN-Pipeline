import numpy as np
from abc import ABC
from layer import initialize_layer
from losses import initialize_loss
from optimizers import initialize_optimizer

def initialize_model(loss, layer_args, optimizer_args): # not really needed but just for convention~
    return NeuralNetwork(loss, layer_args, optimizer_args)
    

class NeuralNetwork(ABC):
    def __init__(self, loss, layer_args, optimizer_args):
        self.layer_args = layer_args
        self.optimizer_args = optimizer_args
        self.layers = []
        for layer_arg in layer_args[:-1]:
            layer = initialize_layer(**layer_arg)
            self.layers.append(layer)
        self.optimizer = initialize_optimizer(optimizer_args)
        self.loss = initialize_loss(loss)

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dLdY):
        params = []
        grads = []
        for layer in self.layers[::-1]:
            dLdY = layer.backward(dLdY)
            params.append(layer.parameters)
            grads.append(layer.gradients)
        return params, grads # note that params, grads are given in order of last layer to first layer
    
    def compute_error(self, y_pred, y_true):
        predicted_classes = np.argmax(y_pred, axis=1)
        true_classes = np.argmax(y_true, axis=1)
        num_errors = np.sum(predicted_classes != true_classes)
        error = num_errors / y_true.shape[0]
        return error

    def train(self, dataset, epochs):
        out_layer_args = self.layer_args[-1]
        out_layer_args["n_out"] = dataset.train_data.y.shape[1]
        out_layer = initialize_layer(**out_layer_args)
        self.layers.append(out_layer)
        
        for epoch in range(epochs):
            train_loss = 0
            train_error = 0
            for _ in range(dataset.train_data.num_batches):
                X_train, y_train = dataset.train_data.sample() 
                y_pred = self.forward(X_train)
                dLdY = self.loss.backward(y_pred, y_train)
                train_loss += self.loss.forward(y_pred, y_train)
                train_error += self.compute_error(y_pred, y_train)
                params, grads = self.backward(dLdY)
                self.optimizer.run(params, grads)
            train_loss /= dataset.train_data.num_batches
            train_error /= dataset.train_data.num_batches   

            if dataset.val_data is not None:
                val_loss = 0
                val_error = 0
                for _ in range(dataset.val_data.num_batches):
                    X_val, y_val = dataset.val_data.sample()
                    y_pred = self.forward(X_val)
                    val_loss += self.loss.forward(y_pred, y_val)
                    val_error += self.compute_error(y_pred, y_val) 
                val_loss /= dataset.val_data.num_batches
                val_error /= dataset.val_data.num_batches   
                print(f"epoch: {epoch}, train loss: {train_loss}, train accuracy: {1-train_error}, val loss: {val_loss}, val accuracy: {1-val_error}")
            else:
                print(f"epoch: {epoch}, train loss: {train_loss}, train accuracy: {1-train_error}")

    def test(self, dataset):
        if dataset.test_data is not None:
            test_loss = 0
            test_error = 0
            for _ in range(dataset.test_data.num_batches):
                X_test, y_test = dataset.test_data.sample()  
                y_pred = self.forward(X_test)               
                test_loss += self.loss.forward(y_pred, y_test)
                test_error += self.compute_error(y_pred, y_test)  
            test_loss /= dataset.test_data.num_batches
            test_error /= dataset.test_data.num_batches
            print(f"Test loss: {test_loss}, test accuracy: {1-test_error}")
            return test_loss
        else:
            raise ValueError("Test data is not available in the dataset.")







