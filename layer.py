import numpy as np
from abc import ABC, abstractmethod
from weights import initialize_weights
from activations import initialize_activations
from collections import OrderedDict
    
class Layer(ABC):
    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def backward(self):
        pass

def initialize_layer(
        name: str,
        activation: str = None,
        weight_init: str = None,
        n_out: int = None,
        kernel_shape: tuple[int, int] = None,
        stride: int = None,
        padding: int = None,
        pooling_type: str = None,
) -> Layer: 
    
    if name == "fully-connected":
        return FullyConnectedLayer(
            activation=activation, 
            weight_init=weight_init, 
            n_out=n_out
        )
    
    elif name == "convolutional":
        return ConvolutionLayer(
            activation=activation,
            weight_init=weight_init,
            out_channel=n_out,
            kernel_shape=kernel_shape,
            stride=stride,
            padding=padding
        )
    
    elif name == "pooling":
        return PoolingLayer(
            pooling_type=pooling_type,
            kernel_shape=kernel_shape,
            stride=stride,
            padding=padding
        )
    
    elif name == "flatten":
        return Flatten()
    
    else:
        raise NotImplementedError

class Flatten(Layer):
    def __init__(self):
        self.hold_shape = None
        self.gradients = {}
        self.parameters = {}

    def forward(self, X):
        """
        Flattens data after convolution or pooling so that
        it can be processed into fully connected layer. 

        Input X: shape (batch, rows, cols, in_channels)
        Output X: shape (batch, rows * cols * in_channels)

        Note: It doesn't really matter what convention
        we use to flatten data. As long as it's consistent
        with the backward method, it will be fine.
        """
        self.hold_shape = X.shape
        out = X.reshape(X.shape[0], -1)
        return out

    def backward(self, dLdY):
        """
        Converts flattened gradients to shape for
        convolution. 

        Input dLdY: shape (batch, rows * cols * in_channels)
        Output dLdX: shape (batch, rows, cols, in_channels)
        """
        dLdX = dLdY.reshape(self.hold_shape) 
        return dLdX
        
class FullyConnectedLayer(Layer):
    def __init__(self, activation, weight_init, n_out):
        self.activation = initialize_activations(activation)
        self.n_out = n_out
        self.n_in = None
        self.weights = initialize_weights(weight_init) 

    def initialize_components(self, X):
        self.n_in = X.shape[1]
        W = self.weights((self.n_in, self.n_out))
        b = np.zeros((1, self.n_out))
        
        self.parameters = OrderedDict({"W": W, "b": b})
        self.cache = OrderedDict({"X": [], "Z": []})
        self.gradients = OrderedDict({"W": np.zeros(W.shape), "b": np.zeros(b.shape)})

    def forward(self, X):
        if self.n_in == None:
            self.initialize_components(X)
        
        W = self.parameters["W"]
        b = self.parameters["b"]
        Z = X @ W + b 
        
        self.cache["Z"] = Z
        self.cache["X"] = X

        return self.activation.forward(Z)
    
    def backward(self, dLdY):
        
        X = self.cache["X"] 
        Z = self.cache["Z"] 
        W = self.parameters["W"]

        dLdZ = self.activation.backward(Z, dLdY) 
        
        dLdW = X.T @ dLdZ 
        dLdb = np.ones((1, X.shape[0])) @ dLdZ 
        dLdX = dLdZ @ W.T 
        
        self.gradients["W"] = dLdW
        self.gradients["b"] = dLdb
        
        return dLdX

class ConvolutionLayer(Layer):
    def __init__(
        self,
        activation: str,
        out_channel: int,
        kernel_shape: tuple[int, int],
        stride: int,
        padding: int,
        weight_init: str = "random",
    ):
        self.kernel_shape = kernel_shape
        self.stride = stride
        self.padding = padding
        self.weights = initialize_weights(weight_init)
        self.in_channel = None
        self.out_channel = out_channel
        self.activation = initialize_activations(activation)

    def initialize_components(self, X):
        self.in_channel = X.shape[3]
        W = self.weights((self.kernel_shape[0], self.kernel_shape[1], self.in_channel, self.out_channel))
        b = np.zeros((1, self.out_channel))
        
        self.parameters = OrderedDict({"W": W, "b": b})
        self.cache = OrderedDict({"X": [], "Z": []})
        self.gradients = OrderedDict({"W": np.zeros(W.shape), "b": np.zeros(b.shape)})

    def forward(self, X):
        if self.in_channel is None:
            self.initialize_components(X)
        
        W = self.parameters["W"]
        b = self.parameters["b"]

        X_padded = np.pad(X, ((0, 0), (self.padding,) * 2, (self.padding,) * 2, (0, 0)))

        out_rows = ((X_padded.shape[1] - self.kernel_shape[0]) // self.stride) + 1
        out_cols = ((X_padded.shape[2] - self.kernel_shape[1]) // self.stride) + 1

        out_matrix = np.zeros((X.shape[0], out_rows, out_cols, self.out_channel)) 
            
        for out_r in range(out_rows):
            for out_c in range(out_cols):
                start_r = out_r * self.stride
                end_r = start_r + self.kernel_shape[0]
                start_c = out_c * self.stride
                end_c = start_c + self.kernel_shape[1]

                out_matrix[:, out_r, out_c, :] = np.sum(X_padded[:, start_r:end_r, start_c:end_c, :][:, :, :, :, None] * W[:, :, :, :], axis=(1,2,3)) + b

                """""
                for channel in range(self.in_channel): # One method is to loop over the in_channels. You can also loop over out_channels instead.
                    start_r = out_r * self.stride
                    end_r = start_r + self.kernel_shape[0]
                    start_c = out_c * self.stride
                    end_c = start_c + self.kernel_shape[1]
                    
                    # Recall: X is of shape (batch_size, X_r, X_c, in_channels) and W is of shape (W_r, W_c, in_channels, out_channels)
                    # X[:, start_r:end_r, start_c:end_c, channel] is shape (batch_size, W_r, W_c)
                    # W[:, :, channel, :] is shape (W_r, W_c, out_channels)
                    # To match the shapes, X[:, start_r:end_r, start_c:end_c, channel][:, :, :, None] is shape (batch_size, W_r, W_c, 1)
                    # The resulting shape is (batch_size, W_r, W_c, out_channels). See notes on NumPy broadcasting.
                    out_matrix[:, out_r, out_c, :] += np.sum(X[:, start_r:end_r, start_c:end_c, channel][:, :, :, None] * W[:, :, channel, :], axis=(1,2))
                    print(out_matrix[:, out_r, out_c, :])
                """""

        self.cache["X"] = X
        self.cache["Z"] = out_matrix
        
        out = self.activation.forward(out_matrix)
        
        return out

    def backward(self, dLdY):
        X = self.cache["X"] # (batch, X_r, X_c, in)
        Z = self.cache["Z"] # (batch, Z_r, Z_c, out)
        W = self.parameters["W"] # (W_r, W_c, in, out)
        b = self.parameters["b"] # (1, out)

        X_padded = np.pad(X, ((0, 0), (self.padding,) * 2, (self.padding,) * 2, (0, 0))) 

        dLdZ = self.activation.backward(Z, dLdY) 
        dLdW = np.zeros_like(W)
        dLdX_padded = np.zeros_like(X_padded)
        dLdb = np.sum(dLdZ, axis=(0,1,2)).reshape(1,-1) # 1 specifies number of rows, -1 automatically determines the number of columns
        
        for out_r in range(Z.shape[1]):
            for out_c in range(Z.shape[2]):
                start_r = out_r * self.stride
                end_r = start_r + self.kernel_shape[0]
                start_c = out_c * self.stride
                end_c = start_c + self.kernel_shape[1]
                
                dLdW[:,:,:,:] += np.sum(X_padded[:, start_r:end_r, start_c:end_c, :][:,:,:,:,None] * dLdZ[:, out_r, out_c, ][:,None,None,None,:], axis=(0))
                #print(dLdZ[:, out_r, out_c, :].shape, "dLdZ", W[:, :, :, :].shape, "W")
                dLdX_padded[:,start_r:end_r,start_c:end_c,:] += np.sum(dLdZ[:, out_r, out_c, :][:, None, None, None, :] * W[:, :, :, :], axis=(4))

        if self.padding > 0:
            dLdX = dLdX_padded[:, self.padding:-self.padding, self.padding:-self.padding, :]
        else:
            dLdX = dLdX_padded
        #print(dLdX_padded.shape, dLdX.shape, "DK")
        self.gradients["W"] = dLdW
        self.gradients["b"] = dLdb
        
        return dLdX
    
class PoolingLayer(Layer):
    def __init__(
        self,
        pooling_type: str,
        kernel_shape: tuple[int, int],
        stride: int,
        padding: int,
    ) -> Layer:
        self.pooling_type = pooling_type
        self.kernel_shape = kernel_shape
        self.stride = stride
        self.padding = padding
        
        self.parameters = {}
        self.gradients = {}
        self.cache = OrderedDict({"X": [], "Z": []})

    def forward(self, X): # X shape (batch, r, c, channel)
    
        X_padded = np.pad(X, ((0, 0), (self.padding,) * 2, (self.padding,) * 2, (0, 0)))

        out_rows = (X_padded.shape[1] - self.kernel_shape[0]) // self.stride + 1
        out_cols = (X_padded.shape[2] - self.kernel_shape[1]) // self.stride + 1
        out_matrix = np.zeros((X.shape[0], out_rows, out_cols, X.shape[3]))

        if self.pooling_type == "max":
            fn = np.max
        elif self.pooling_type == "average":
            fn = np.mean
        else:
            raise NotImplementedError("Pooling type not supported")
        
        for out_r in range(out_rows):
            for out_c in range(out_cols):
                start_r = out_r * self.stride
                end_r = start_r + self.kernel_shape[0]
                start_c = out_c * self.stride
                end_c = start_c + self.kernel_shape[1]

                out_matrix[:, out_r, out_c, :] = fn(X_padded[:, start_r:end_r, start_c:end_c, :], axis=(1,2))

        self.cache["X"] = X
        self.cache["Z"] = out_matrix

        return out_matrix
    
    def backward(self, dLdY): # dLdY = dLdZ since no activation in pooling
        X, Z = self.cache["X"], self.cache["Z"]
        X_padded = np.pad(X, ((0, 0), (self.padding,) * 2, (self.padding,) * 2, (0, 0))) 

        out_rows = (X_padded.shape[1] - self.kernel_shape[0]) // self.stride + 1
        out_cols = (X_padded.shape[2] - self.kernel_shape[1]) // self.stride + 1

        dLdZ = dLdY
        dLdX_padded = np.zeros_like(X_padded)

        for out_r in range(out_rows):
            for out_c in range(out_cols):
                start_r = out_r * self.stride
                end_r = start_r + self.kernel_shape[0]
                start_c = out_c * self.stride
                end_c = start_c + self.kernel_shape[1]

                if self.pooling_type == "max":
                    # (batch, patch_r, patch_c, channel)
                    dZdX = (Z[:, out_r, out_c, :] == X_padded[:, start_r:end_r, start_c:end_c, :]).astype(int)
                elif self.pooling_type == "average":
                    # (patch_r, patch_c) -> (1, patch_r, patch_c, 1)
                    dZdX = np.ones((out_rows, out_cols)) * 1/(self.kernel_shape[0] * self.kernel_shape[1])[None, :, :, None]
                # (batch, patch_r, patch_c, channel) += (batch, 1, 1 channel) * (depdends)
                dLdX_padded[:, start_r:end_r, start_c:end_c, :] += dLdZ[:, out_r, out_c, :][:, None, None, :] * dZdX

        dLdX = dLdX_padded[:, self.padding:-self.padding, self.padding:-self.padding, :]
    
        return dLdX

"""""
np.random.seed(0)
layer_args = {"type": "convolutional"}
layer = initialize_layer(layer_args)

#X = np.random.randint(0, 3, size = (1, 3, 3, 2)) # batch size, r, c, channel
X = np.random.randint(0, 3, size = (1, 3, 3, 1)) #np.random.randint(0, 3, size = (1, 5, 5, 2))
Z = np.random.randint(0, 3, size = (1, 2, 2, 2)) #np.random.randint(0, 3, size = (1, 2, 2, 2))
W = np.random.randint(0, 3, size = (2, 2, 1, 2)) #np.random.randint(0, 3, size = (3, 3, 2, 2))
dLdX = np.zeros_like(X)
dLdW = np.zeros_like(W)
print(np.sum(Z, axis=(0,1,2)).reshape(1,-1).shape, Z.shape)
for out_r in range(Z.shape[1]):
    for out_c in range(Z.shape[2]):
        start_r = out_r * 1
        end_r = start_r + 2
        start_c = out_c * 1
        end_c = start_c + 2
        dLdW[:,:,:,:] += np.sum(X[:, start_r:end_r, start_c:end_c, :][:,:,:,:,None] * Z[:, out_r, out_c, ][:,None,None,None,:], axis=(0))
        dLdX[:,start_r:end_r,start_c:end_c,:] += np.sum(Z[:, out_r, out_c, :][:,None,None,None,:] * W[:, :, :, :], axis=(4))
        

# (r, c, in_channel, out_channel) += (batch size, r, c, in_channel) * (batch, out_channel)

print(X[0,:,:,0], '\n\n')#, X[0,:,:,1], '\n\n')
print(Z[0,:,:,0], '\n\n', Z[0,:,:,1], '\n\n')
print("filter", W[:,:,0,0], '\n\n', W[:,:,0,1], '\n\n')
#print("dLdW", dLdW[:,:,0,1], '\n\n')
print("dLdX", dLdX[0,:,:,0])
#layer.forward(X)

#W = np.random.randint(0, 3, size = (2, 2, 2, 2)) # r, c, in_channel, out_channel (# filters)
#print(X[0,:,:,0], '\n\n', X[0,:,:,1], '\n\n')
#rint(W[:, :, 0, 1])
#print(layer.parameters["W"][:, :, 1, 0])
#print(layer.parameters)

np.random.seed(0)
X = np.random.randint(0, 3, size = (2, 4, 4, 2))
print(X[0,:,:,0], X[0,:,:,1], "X", "\n\n")
X_padded = np.pad(X, ((0, 0), (1,) * 2, (1,) * 2, (0, 0)))

kernel_shape = (2,2)
stride = 2
out_rows = (X_padded.shape[1] - kernel_shape[0]) // stride + 1
out_cols = (X_padded.shape[2] - kernel_shape[1]) // stride + 1
out_matrix = np.zeros((X.shape[0], out_rows, out_cols, X.shape[3]))

fn = np.max
#fn = np.mean

for out_r in range(out_rows):
    for out_c in range(out_cols):
        start_r = out_r * stride
        end_r = start_r + kernel_shape[0]
        start_c = out_c * stride
        end_c = start_c + kernel_shape[1]

        out_matrix[:, out_r, out_c, :] = fn(X_padded[:, start_r:end_r, start_c:end_c, :], axis=(1,2))

print(out_matrix[0,:,:,0], out_matrix[0,:,:,1])
"""""