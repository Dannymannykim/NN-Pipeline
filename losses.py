import numpy as np
from abc import ABC, abstractmethod

def initialize_loss(loss):
    if loss == "mse":
        return MSE()
    elif loss == "bce":
        return BinaryCrossEntropy()
    elif loss == "cross_entropy":
        return CrossEntropy()
    else:
        raise NotImplementedError

class Loss(ABC):
    @abstractmethod
    def forward(self, y_pred, y_true):
        """Compute the loss value."""
        pass

    @abstractmethod
    def backward(self, y_pred, y_true):
        """Compute the gradient of the loss with respect to predictions."""
        pass

class MSE(Loss):
    def forward(self, y_pred, y_true):
        loss = np.mean((y_pred - y_true)**2)
        return loss

    def backward(self, y_pred, y_true):
        n = len(y_pred)
        dLdY = 2/n * (y_pred - y_true)
        return dLdY

class BinaryCrossEntropy(Loss):
    def forward(self, y_pred, y_true):
        n = len(y_pred)
        loss = -(1/n) * np.sum(y_true * np.log(y_pred) + (1-y_true) * np.log(1 - y_pred))
        return loss

    def backward(self, y_pred, y_true):
        n = len(y_pred)
        dLdY = 1/n * (y_pred - y_true)
        return dLdY
    
class CrossEntropy(Loss):
    """Cross entropy loss function."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Computes the loss for predictions `Y_hat` given one-hot encoded labels
        `Y`.

        Parameters
        ----------
        Y      one-hot encoded labels of shape (batch_size, num_classes)
        Y_hat  model predictions in range (0, 1) of shape (batch_size, num_classes)

        Returns
        -------
        a single float representing the loss
        """
        ### YOUR CODE HERE ###
        #print(y_pred, y_true, y_true.shape[0])
        
        m = y_true.shape[0]
        return (-1/m) * np.sum(y_true*np.log(y_pred))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Backward pass of cross-entropy loss.
        NOTE: This is correct ONLY when the loss function is SoftMax.

        Parameters
        ----------
        Y      one-hot encoded labels of shape (batch_size, num_classes)
        Y_hat  model predictions in range (0, 1) of shape (batch_size, num_classes)

        Returns
        -------
        the gradient of the cross-entropy loss with respect to the vector of
        predictions, `Y_hat`
        """
        ### YOUR CODE HERE ###
        #print(y_pred, y_true, "X")
        m = y_true.shape[0]
        return (-1/m) * y_true/y_pred