import numpy as np
from abc import ABC, abstractmethod

def initialize_activations(activation):
    if activation == "sigmoid":
        return Sigmoid()
    if activation == "relu":
        return ReLu()
    if activation == "softmax":
        return SoftMax()
    else:
        raise NotImplementedError

class ActivationFunction(ABC):
    """
    Base class for all activation functions. Each activation function
    should implement the forward and backward methods.
    """
    @abstractmethod
    def forward(self, Z):
        """
        The forward pass of the activation function. This method applies
        the activation function to the input `Z` and returns the output Y.
        Keep in mind that for each layer i, Y^[i] = fn(Z^[i]).
        
        Args:
            Z (numpy array): The input to the activation function, typically
                             the weighted sum of inputs.
                             
        Returns:
            Y (numpy array): The output after applying the activation function.
        """
        pass

    @abstractmethod
    def backward(self, Z, dLdY):
        """
        The backward pass of the activation function. This method calculates
        the gradient of the loss with respect to `Z` (the input to the activation 
        function) by using the derivative of the activation function. For the sake
        of abstraction, we fully compute dLdZ and not just dYdZ within this method.
        As review, dLdZ = dLdY * dYdZ.
        
        Args:
            Z (numpy array): The input to the activation function, typically
                             the weighted sum of inputs to the layer.
            dLdY (numpy array): The gradient of the loss with respect to the output
                               of the activation function (i.e., the gradient from
                               the next layer).
                             
        Returns:
            dLdZ (numpy array): The gradient of the loss with respect to the input `Z`.

        Note: 
            dYdZ is the same shape as Z when the activation function is
            applied element-wise.
        """
        pass

class SoftMax(ActivationFunction): # generally applied to output
    def forward(self, Z): 
        # Subtract the max value for numerical stability. Due to the nature of
        # exponential functions, large numbers can explode. To prevent that, this
        # step is extremely common and has no significant downsides.
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        Y = np.exp(Z_shifted) / np.sum(np.exp(Z_shifted), axis=1, keepdims=True)
        return Y # axis: 0 (operate along rows), 1 (operate along cols); we use 1 since each row in Z represents hidden nodes pertaining to each sample of the batch.

    def backward(self, Z, dLdY): # note for debug purposes that dLdY is shape (k,) which is interpreted as (1,k)
        # Notice that for softmax (unlike sigmoid and relu) we don't simply apply a
        # transformation independently to each element of vec Z (forget batches for now), 
        # i.e. the output of Z_i depends not only of Z_i but also all elements of Z due 
        # to the summation. Hence, computing the gradient isn't as simple and we must 
        # compute the Jacobian.
        # When computing the Jacobian, we essentially compute m smaller Jacobians independently (look at notes :)).
        dLdZ = []
        Y = self.forward(Z)
        for i in range(Z.shape[0]): # we loop over the num of samples; we're just computing gradients sample by sample
            dYdZ_Jacobian_i = np.diag(Y[i]) - np.outer(Y[i], Y[i]) # we use outer product for simple computation
            dLdZ_i = dLdY[i] @ dYdZ_Jacobian_i # dLdZ_i and dLdY[i] has shape (1,n^l), dYdZ_Jacobian_i has shape (n^l,n^l)
            dLdZ.append(dLdZ_i)
        return np.array(dLdZ) 

class ReLu(ActivationFunction):
    def forward(self, Z):
        Y = np.maximum(0, Z)
        return Y

    def backward(self, Z, dLdY):
        dYdZ = np.where(Z > 0, 1, 0)
        dLdZ = dLdY * dYdZ
        return dLdZ # np.where(Z > 0, dLdY, 0) would be cleaner, but for the sake of visualizing the chain rule we'll keep it the way above.

class Sigmoid(ActivationFunction):
    def forward(self, X):
        Y = 1 / (1 + np.exp(-X))
        return Y

    def backward(self, Z, dLdY):
        Y = self.forward(Z)
        dYdZ = Y * (1 - Y)
        dLdZ = dLdY * dYdZ
        return dLdZ
