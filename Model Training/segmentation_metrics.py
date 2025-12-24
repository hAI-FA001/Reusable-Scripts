import tensorflow as tf
import keras
import tensorflow.keras.backend as K

@keras.saving.register_keras_serializable('custom', 'precision')
def precision(yt, yp):
    #yt = K.argmax(yt, axis=-1)
    #yp = K.argmax(yp, axis=-1)

    yt = K.flatten(yt)
    yp = K.flatten(yp)

    yt = yt == 1
    yp = yp >= 0.5

    yt = K.cast(yt, tf.int32)
    yp = K.cast(yp, tf.int32)

    tp = (yt == 1) & (yp == 1)
    fp = (yt == 0) & (yp == 1)

    tp = K.sum(K.cast(tp, tf.float32))
    fp = K.sum(K.cast(fp, tf.float32))
    
    return tp / (tp + fp + K.epsilon())

@keras.saving.register_keras_serializable('custom', 'recall')
def recall(yt, yp):
    # yt = K.argmax(yt, axis=-1)
    # yp = K.argmax(yp, axis=-1)

    yt = K.flatten(yt)
    yp = K.flatten(yp)

    yt = yt == 1
    yp = yp >= 0.5

    yt = K.cast(yt, tf.int32)
    yp = K.cast(yp, tf.int32)

    tp = (yt == 1) & (yp == 1)
    fn = (yt == 1) & (yp == 0)
    
    tp = K.sum(K.cast(tp, tf.float32))
    fn = K.sum(K.cast(fn, tf.float32))

    return tp / (tp + fn + K.epsilon())

@keras.saving.register_keras_serializable('custom', 'f1-score')
def f1_score(yt, yp):
    p, r = precision(yt, yp), recall(yt, yp)
    return (2*p*r) / (p + r + K.epsilon())

@keras.saving.register_keras_serializable('custom', 'dice')
def dice(yt, yp, smooth=1.):
    # yt = K.argmax(yt, axis=-1)
    # yp = K.argmax(yp, axis=-1)

    yt = yt == 1
    yp = yp >= 0.5

    yt = K.cast(yt, tf.int32)
    yp = K.cast(yp, tf.int32)
    
    yt_f = K.reshape(K.cast(yt, tf.float32), [-1])
    yp_f = K.reshape(K.cast(yp, tf.float32), [-1])

    intersection = K.sum(yt_f * yp_f)
    return (2. * intersection + smooth) / (K.sum(yt_f) + K.sum(yp_f) + smooth)

@keras.saving.register_keras_serializable('custom', 'iou')
def iou(yt, yp):
    #yt = K.argmax(yt, axis=-1)
    #yp = K.argmax(yp, axis=-1)


    #yt = (yt == 1)
    #yp = (yp == 1)

    yt = K.flatten(yt)
    yp = K.flatten(yp)

    yt = yt == 1
    yp = yp >= 0.5

    yt = K.cast(yt, tf.int32)
    yp = K.cast(yp, tf.int32)

    #yt = K.cast(yt, tf.float32)
    #yp = K.cast(yp, tf.float32)

    ious = []
    for target in [1]:
        tp = (yt == target) & (yp == target)
        fp = (yt != target) & (yp == target)
        fn = (yt == target) & (yp != target)

        tp = K.sum(K.cast(tp, tf.float32))
        fp = K.sum(K.cast(fp, tf.float32))
        fn = K.sum(K.cast(fn, tf.float32))

        iou =  tp / (tp + fp + fn + K.epsilon())
        ious.append(iou)

    return sum(ious) / len(ious)

    #i = K.sum(yt * yp)
    #u = K.sum(yt) + K.sum(yp) - i

    #return i / (u + K.epsilon())
