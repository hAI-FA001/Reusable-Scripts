import tensorflow as tf
import numpy as np


class CosineAnnealing(tf.keras.callbacks.Callback):
    def __init__(self, T_max, eta_min=0, initial_lr=1e-3, verbose=0):
        super(CosineAnnealing, self).__init__()

        self.T_max = T_max
        self.eta_min = eta_min
        self.initial_lr = initial_lr
        self.verbose = verbose
        self.history = []

    def on_epoch_begin(self, epoch, logs=None):
        if not hasattr(self.model.optimizer, "learning_rate"):
            raise ValueError('Optimizer must have "learning_rate" attribute.')

        lr = (
            self.eta_min
            # + (self.model.optimizer.learning_rate - self.eta_min)
            + (self.initial_lr - self.eta_min)
            * (1 + np.cos(np.pi * epoch / self.T_max))
            / 2
        )

        self.model.optimizer.learning_rate =  lr
        self.history.append(lr)

        if self.verbose > 0:
            print(
                f"\nEpoch {epoch+1:05d}: Setting Learning Rate to {lr}"
            )
