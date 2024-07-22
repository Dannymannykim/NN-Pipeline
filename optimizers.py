import numpy as np

def initialize_optimizer(optimizer_args):
    if optimizer_args["name"] == "GradientDescent":
        return GradientDescent(optimizer_args["learning_rate"], 
                               optimizer_args["clip_norm_thresh"],
                               optimizer_args["momentum"])

class GradientDescent():
    def __init__(self, learning_rate, clip_norm_thresh, momentum):
        self.learning_rate = learning_rate
        self.clip_norm_thresh = clip_norm_thresh
        self.momentum = momentum
        self.vel_cache = {}

    def run(self, params, grads):
        
        for i in range(len(params)):
            if params[i]:
                #print(params[i], i, "D")
                W = params[i]["W"]
                b = params[i]["b"]
                dLdW = grads[i]["W"]
                dLdb = grads[i]["b"]

                if "W" + str(i) not in self.vel_cache:
                    self.vel_cache["W" + str(i)] = np.zeros_like(W)
                    self.vel_cache["b" + str(i)] = np.zeros_like(b)

                if self.clip_norm_thresh is not None:
                    norm_dW = np.linalg.norm(dLdW)
                    norm_db = np.linalg.norm(dLdb)
                    if norm_dW > self.clip_norm_thresh:
                        dLdW = dLdW * (self.clip_norm_thresh / norm_dW)
                    if norm_db > self.clip_norm_thresh:
                        dLdb = dLdb * (self.clip_norm_thresh / norm_db)

                self.vel_cache["W" + str(i)] = self.momentum * self.vel_cache["W" + str(i)] + dLdW
                self.vel_cache["b" + str(i)] = self.momentum * self.vel_cache["b" + str(i)] + dLdb

                params[i]["W"] = W - self.learning_rate * self.vel_cache["W" + str(i)]
                params[i]["b"] = b - self.learning_rate * self.vel_cache["b" + str(i)]
