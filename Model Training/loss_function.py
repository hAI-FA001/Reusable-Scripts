from tensorflow.keras import backend as K

def dice_focal(yt, yp):
    from keras_unet_collection import losses
    return losses.dice(yt, yp) + losses.focal_tversky(yt, yp)

def jaccard(y_true, y_pred, smooth=100):
    intersection = K.sum(K.abs(y_true * y_pred), axis=-1)
    sum_ = K.sum(K.abs(y_true) + K.abs(y_pred), axis=-1)
    jac = (intersection + smooth) / (sum_ - intersection + smooth)
    return (1 - jac) * smooth
