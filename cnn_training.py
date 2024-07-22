import numpy as np
from abc import ABC, abstractmethod
from nn_models import initialize_model
from dataset import initialize_dataset

# To begin, think of how might one initialize a single-layer neural network.
# The first step would be to define the structure of the network, including the
# size of the layers, activation functions, loss, optimizer, etc.

def create_convolution_layer_args(kernel_shape, stride, padding, n_out):
    return {
        "name": "convolutional",
        "activation": "relu",
        "kernel_shape": kernel_shape,
        "stride": stride,
        "padding": padding,
        "n_out": n_out,
        "weight_init": "he_uniform",
    }

def create_pooling_layer_args(pooling_type, kernel_shape, stride, padding):
    return {
        "name": "pooling",
        "pooling_type": pooling_type,
        "kernel_shape": kernel_shape,
        "stride": stride,
        "padding": padding,
    }

def create_hidden_layer_args(n_out):
    return {
        "name": "fully-connected", 
        "activation": "relu", #sigmoid for xor
        "n_out": n_out,
        "weight_init": "he_uniform",
    }

flatten = {
    "name": "flatten",
}

fc_out_args = { # perhaps add weight initialization
    "name": "fully-connected",
    "activation": "softmax", #sigmoid for xor
    "n_out": None, # set by dataset
    "weight_init": "he_uniform",
}
    
hidden_layer_sizes = [120, 84]#[64, 128, 64] # we like powers of 2! (not factorial :D)

layer_args = [
    create_convolution_layer_args(kernel_shape=(5,5), stride=1, padding=1, n_out=6), 
    #create_pooling_layer_args(pooling_type="max", kernel_shape=(2,2), stride=2, padding=0),
    
    create_convolution_layer_args(kernel_shape=(5,5), stride=1, padding=0, n_out=16),
    #create_pooling_layer_args(pooling_type="max", kernel_shape=(2,2), stride=2, padding=0),

    flatten,

    *[create_hidden_layer_args(n_out) for n_out in hidden_layer_sizes],

    fc_out_args,
]

optimizer_args = {
    "name": "GradientDescent",
    "learning_rate": 0.01, #0.1 for xor
    "clip_norm_thresh": 1.0,
    "momentum": 0.9,
}

model_args = {
    "loss": "cross_entropy", #mse for xor
    "layer_args": layer_args,
    "optimizer_args": optimizer_args,
}

data_args = {
    "name": "mnist",
    "batch_size": 16, # If None, assume batch GD; set to 1 for standard SGD
}

#np.random.seed(0)
model = initialize_model(
    loss = model_args["loss"],
    layer_args = model_args["layer_args"],
    optimizer_args = model_args["optimizer_args"]
)

dataset = initialize_dataset(data_args["name"], data_args["batch_size"])
epochs = 5
model.train(dataset, epochs)
#model.test(dataset)

print("complete!")