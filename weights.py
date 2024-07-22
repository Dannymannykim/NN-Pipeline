import numpy as np
from abc import ABC, abstractmethod
import math 

def initialize_weights(weight_init):
    if weight_init == "random":
        return RandomWeights()
    elif weight_init == "xavier":
        return XavierUniformWeights()
    elif weight_init == "he_uniform":
        return HeUniform()
    else:
        raise NotImplementedError

class WeightInitializer(ABC):
    @abstractmethod
    def __call__(self, shape: tuple):
        """
        Initialize weights for a layer with given input and output dimensions.
        """
        pass
    
class RandomWeights(WeightInitializer):
    def __call__(self, shape):
        return np.random.rand(*shape) 

class XavierUniformWeights(WeightInitializer):
    def __call__(self, n_in, n_out):
        limit = np.sqrt(6 / (n_in + n_out))
        W = np.random.uniform(-limit, limit, size=(n_in, n_out))
        return W
    
class HeUniform(WeightInitializer):
    def __call__(self, shape):
        fan = shape[0]
        gain = 1
        std = gain / math.sqrt(fan)
        a = math.sqrt(3.0) * std
        W = np.random.uniform(-a, a, size=shape)
        return W