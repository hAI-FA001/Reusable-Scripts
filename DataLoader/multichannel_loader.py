import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf
import tifffile
import matplotlib.pyplot as plt


def make_multichannel_data_loader_exp(path):
    list_ds = tf.data.Dataset.list_files(path + os.sep + "*", shuffle=False)
    print("Files")
    for f in list_ds.take(5):
        print(f.numpy())
    print("End FIles")

    print()

    print("Sample Image")
    for f in list_ds.take(1):
        content = tf.io.read_file(f.numpy())
        print(type(content))
        print(len(content.numpy()))
        im = tifffile.imread(f.numpy().decode())
        print(im.shape)
    print("End Sample Image")

    print()


def dataloader(tifPath, maskPath, inputShape, maskShape):
    def tif_gen(tifPath, files):
        tifPath = tifPath.decode()
        for f in files:
            f = f.decode()
            im = tifffile.imread(f"{tifPath}{os.sep}{f}")

            im = tf.cast(im, tf.float32)
            im = tf.math.l2_normalize(im, axis=[-1])
            im = im.numpy()
            yield im

    def mask_gen(maskPath, files):
        maskPath = maskPath.decode()
        for f in files:
            f = f.decode()
            im = tifffile.imread(f"{maskPath}{os.sep}{f}")
            im = tf.cast((im != 0), dtype=tf.float32)
            im = tf.math.reduce_max(im, axis=-1)
            im = tf.expand_dims(im, axis=-1)
            yield im

    files = list(os.listdir(tifPath))

    tif_dataset = tf.data.Dataset.from_generator(
        tif_gen,
        args=[tifPath, files],
        output_signature=tf.TensorSpec(shape=inputShape, dtype=tf.float32),
    )

    mask_dataset = tf.data.Dataset.from_generator(
        mask_gen,
        args=[maskPath, files],
        output_signature=tf.TensorSpec(shape=maskShape, dtype=tf.float32),
    )

    dataset = tf.data.Dataset.zip((tif_dataset, mask_dataset))
    
    for tif, mask in dataset.take(1):
        print(tif.shape, mask.shape)

        plt.subplot(121)
        plt.imshow(tif[:, :, :3])
        plt.axis("off")

        plt.subplot(122)
        plt.imshow(mask)
        plt.axis("off")

        plt.show()


if __name__ == "__main__":
    dataloader(
        input("Training images dir: "),
        input("Training segmentation (binary) dir: "),
        tuple(map(int, input("Input shape e.g. (256, 256, 5): ").strip('()').split(','))),
        tuple(map(int, input("Segmentation shape e.g. (256, 256, 1): ").strip('()').split(','))),
    )
