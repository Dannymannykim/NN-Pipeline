import numpy as np
from utils import min_max_normalize, integers_to_one_hot
import math

def initialize_dataset(dataset_name, batch_size):
    if dataset_name == "xor":
        X = np.array([[0,0], [0,1], [1,0], [1,1]])
        y = np.array([[0], [1], [1], [0]])
        return DataSet(X, y, batch_size=batch_size)
    
    elif dataset_name == "iris":
        X_train = np.load('datasets/iris/iris_train_data.npy') # (105,4)
        y_train = np.load('datasets/iris/iris_train_labels.npy') # (105,3) one-hot encoded

        X_val = np.load('datasets/iris/iris_val_data.npy')
        y_val = np.load('datasets/iris/iris_val_labels.npy')
        
        X_test = np.load('datasets/iris/iris_test_data.npy')
        y_test = np.load('datasets/iris/iris_test_labels.npy')

        #minmax normalize seems to underperform for iris
        X_train_norm = X_train#min_max_normalize(X_train)
        X_val_norm = X_val#min_max_normalize(X_val)
        X_test_norm = X_test#min_max_normalize(X_test)
        
        return DataSet(
            X_train=X_train_norm, y_train=y_train, 
            X_val=X_val_norm, y_val=y_val, 
            X_test=X_test_norm, y_test=y_test, 
            batch_size=batch_size
        )
    
    elif dataset_name == "mnist":
        X_train = np.load('datasets/mnist/mnist_train_data.npy') # 
        y_train = np.load('datasets/mnist/mnist_train_labels.npy')

        X_val = np.load('datasets/mnist/mnist_val_data.npy')
        y_val = np.load('datasets/mnist/mnist_val_labels.npy')

        X_train = X_train.astype(np.float32) / 255.0
        X_val = X_val.astype(np.float32) / 255.0

        y_train = integers_to_one_hot(y_train, 9)
        y_val = integers_to_one_hot(y_val, 9)

        return DataSet(
            X_train=X_train, y_train=y_train, 
            X_val=X_val, y_val=y_val,
            batch_size=batch_size 
        )
    
class Data():
    def __init__(self, X, y, batch_size):
        self.X = X
        self.y = y
        if batch_size is None: # if None just consider it batch GD
            batch_size = X.shape[0]
        self.batch_size = batch_size
        self.curr_batch = 0
        self.num_batches = math.ceil(self.X.shape[0] / batch_size)
    
    def shuffle(self):
        shuffled_idx = np.random.permutation(self.X.shape[0])
        self.X = self.X[shuffled_idx]
        self.y = self.y[shuffled_idx]
        
    def sample(self):
        if self.curr_batch == 0:
            self.shuffle()
        
        start = self.curr_batch * self.batch_size 
        end = min(start + self.batch_size, self.X.shape[0])
        self.curr_batch += 1
        self.curr_batch = self.curr_batch % self.num_batches # we want to reset so that we shuffle every epoch
        return self.X[start:end], self.y[start:end]
    
class DataSet():
    def __init__(self, X_train, y_train, X_val=None, y_val=None, X_test=None, y_test=None, batch_size=None): 
        self.train_data = Data(X_train, y_train, batch_size)
        self.val_data = None
        self.test_data = None
        
        if X_val is not None:
            self.val_data = Data(X_val, y_val, batch_size)

        if X_test is not None:
            self.test_data = Data(X_test, y_test, batch_size)
        
        self.batch_size = batch_size

