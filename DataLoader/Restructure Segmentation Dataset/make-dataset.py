import click
import time
import math
import random
import logging

from patch_utils import make_patches
from filter_utils import filter_images
from keras_utils import restructure_and_split

logger = logging.getLogger("data-pipeline")

@click.command()
@click.option("--input", "input", required=True)
@click.option("--output", "output", required=True)
@click.option(
    "--patch-size", "patchSize", required=True, default=256, type=int, show_default=True
)
@click.option("--images-suffix", "imagesSuffix", default="TIF/", show_default=True)
@click.option("--masks-suffix", "masksSuffix", default="Mask/", show_default=True)
@click.option("--scale", "scale", default=1, type=float, show_default=True)
@click.option(
    "--filter-percent", "filterPercent", default=0.01, type=float, show_default=True
)
@click.option(
    "--overlap-percent", "overlapPercent", default=0.0, type=float, show_default=True
)
def pipeline(
    input: str,
    output: str,
    patchSize: int,
    imagesSuffix: str,
    masksSuffix: str,
    scale: float,
    filterPercent: float,
    overlapPercent: float,
):
    if input[-1] not in ["/", "\\"]:
        input += "/"
    if output[-1] not in ["/", "\\"]:
        output += "/"

    start = time.perf_counter()

    print("Making Patches")
    patchesBase = make_patches(
        imagesSuffix, masksSuffix, input, output, patchSize, scale, overlapPercent
    )
    # patchesBase = f"{output}{patchSize}_patches/"

    print("Filtering Images")
    # usefulBase = filter_useless(patchesBase, imagesSuffix, masksSuffix, filterPercent)
    useful = filter_images(patchesBase, imagesSuffix, masksSuffix, filterPercent)
    # usefulBase = f"{patchesBase}images_with_useful_info/"

    print("Performing Train/Test Split")
    # trainTestBase = f"{output}train-test/"
    # splitfolders.ratio(usefulBase, trainTestBase, seed=42, ratio=(.8, .2), group_prefix=None)

    num_train = math.ceil(0.8 * len(useful))
    random.shuffle(useful)
    train = useful[:num_train]
    val = useful[num_train:]

    print("Restructuring for Keras Data Loader")
    # restructure_for_loaders(output, trainTestBase, imagesSuffix, masksSuffix)
    restructure_and_split(output, train, val)

    end = time.perf_counter()
    print(f"Took Total {end - start}s / {(end - start) / 60}m")


if __name__ == "__main__":
    # logger_conf_only_msg = dict(
    #     level=logging.DEBUG,
    #     filename="out.log",
    #     format="%(msg)s",
    # )
    # logger_conf_formatted = dict(
    #     level=logging.DEBUG,
    #     filename="out.log",
    #     format="[%(asctime)s %(filename)s %(funcName)s %(lineno)s] %(levelname)s:%(name)s %(msg)s",
    # )
    logger_conf_formatted_2 = dict(
        level=logging.DEBUG,
        filename="out.log",
        format="[%(asctime)20s | %(funcName)10.10s... %(lineno)5.5s] %(levelname)5.5s %(msg)s",
    )

    logging.basicConfig(**logger_conf_formatted_2)
    logger.info("-" * 10 + " START " + "-" * 10)
    pipeline()
