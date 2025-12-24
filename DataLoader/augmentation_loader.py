import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf
import numpy as np
import tifffile
import albumentations as A
import matplotlib.pyplot as plt


class AugmentedLoader(tf.keras.utils.Sequence):
    def __init__(self, img, mask, batch_size, is_train=True, **kwargs):
        super().__init__(**kwargs)

        self.img = img
        self.mask = mask

        self.batch_size = batch_size

        self.img_files = os.listdir(img)
        self.mask_files = os.listdir(mask)
        self.is_train = is_train

        self.on_epoch_end()

        self.aug_pipeline = None
        if self.is_train:
            self.aug_pipeline = A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Rotate(limit=20, p=0.5),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2,
                        contrast_limit=0.2,
                        p=0.3,
                    ),
                    A.GaussianBlur(blur_limit=3, p=0.2),
                    A.ElasticTransform(alpha=1, sigma=5, p=0.2),
                ]
            )

    def __len__(self):
        return int(np.ceil(len(self.img_files) / self.batch_size))

    def __getitem__(self, idx):
        i = idx * self.batch_size
        batch_images = []
        batch_masks = []

        for j in range(i, min(i + self.batch_size, len(self.img_files))):
            img = os.path.join(self.img, self.img_files[j])
            mask = os.path.join(self.mask, self.mask_files[j])
            print("Loading:")
            print("- Image:", img)
            print("- Mask:", mask)

            img = tifffile.imread(img)
            img = img / 255.0

            mask = tifffile.imread(mask)
            mask = mask[:, :, 0]  # take any of R,G or B
            mask = tf.cast((mask != 0), tf.float32)
            mask = tf.expand_dims(mask, axis=-1)
            mask = mask.numpy()

            if self.is_train and self.aug_pipeline:
                augmented = self.aug_pipeline(image=img, mask=mask)
                img, mask = augmented["image"], augmented["mask"]

            batch_images.append(img)
            batch_masks.append(mask)

        return np.array(batch_images), np.array(batch_masks)

    def on_epoch_end(self):
        if self.is_train:
            combined = list(zip(self.img_files, self.mask_files))
            np.random.shuffle(combined)
            self.img_files[:], self.mask_files[:] = zip(*combined)


if __name__ == "__main__":
    dataset = AugmentedLoader(
        img=input("Training images dir: "),
        mask=input("Segmentation (binary) dir: "),
        batch_size=1,
        is_train=True,
    )

    print("Total:", len(dataset))

    show = None
    for tif, mask in dataset:
        print(tif.shape, mask.shape)
        tif, mask = tif[0, ...], mask[0, ...]
        tif = tif[:, :, :3]

        if mask.max() != 1:
            continue

        print(tif.shape, mask.shape)
        print(tif.min(), tif.max())
        print(mask.min(), mask.max())

        plt.subplot(121)
        plt.imshow(tif)
        plt.axis("off")

        plt.subplot(122)
        plt.imshow(mask)
        plt.axis("off")

        plt.show()

        if show:
            show -= 1
            if show <= 0:
                break
