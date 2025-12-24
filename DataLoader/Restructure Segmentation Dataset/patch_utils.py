import logging

logger = logging.getLogger("data-pipeline")


def make_patches(
    imagesSuffix, masksSuffix, input, output, patchSize, scale, overlapPercent
):
    import os

    patchesBase = f"{output}{patchSize}_patches/"
    print(f"Patches Base Dir: {patchesBase}")

    if not os.path.exists(f"{patchesBase}{imagesSuffix}"):
        os.makedirs(f"{patchesBase}{imagesSuffix}")

    if not os.path.exists(f"{patchesBase}{masksSuffix}"):
        os.makedirs(f"{patchesBase}{masksSuffix}")

    patchify(patchesBase, input, imagesSuffix, patchSize, scale, overlapPercent)
    patchify(patchesBase, input, masksSuffix, patchSize, scale, overlapPercent)

    return patchesBase


def patchify(patchesBase, input, suffix, patchSize, scale, overlapPercent):
    import os
    from tqdm import tqdm
    import concurrent.futures as cf

    print(f"Processing images from {input}{suffix}")
    for path, _, _ in (t := tqdm(os.walk(f"{input}{suffix}"))):
        images = os.listdir(path)
        t.set_description_str(f"Found {len(images)} images")

        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            futures = []
            for i, img_name in tqdm(enumerate(images), total=len(images), leave=False):
                if not img_name.endswith(".tif") and not img_name.endswith(".png"):
                    continue

                futures.append(
                    (
                        img_name,
                        ex.submit(
                            # handle_image,
                            handle_multichannel,
                            img_name,
                            path,
                            patchesBase,
                            suffix,
                            patchSize,
                            scale,
                            overlapPercent,
                        ),
                    )
                )
                t.set_description_str(f"[{i:05}] Submitted Tasks {len(futures)}")
                # break

            for img, f in (t2 := tqdm(futures, leave=False)):
                t2.set_description_str(f"Waiting for {img}")
                f.result()


def handle_image(img_name, path, patchesBase, suffix, patchSize, scale, overlapPercent):
    import os
    import cv2
    import numpy as np
    from PIL import Image
    from patchify import patchify

    import concurrent.futures as cf
    from tqdm import tqdm, trange

    Image.MAX_IMAGE_PIXELS = None

    logger.info(f"[{img_name}] Loading {img_name}")
    just_img_name = os.path.splitext(img_name)[0]
    img = cv2.imread(f"{path}/{img_name}", cv2.IMREAD_UNCHANGED)

    # ensure there are 3 dims
    if img.dtype != np.int32 and len(img.shape) != 3:
        logger.debug(f"[{img_name}] Re-Loading as COLOR")
        img = cv2.imread(f"{path}/{img_name}", cv2.IMREAD_COLOR)

    # handle label img
    if (
        img.dtype == np.int32 and img.shape[-1] != 4
    ):  # handle 4-channel RGB + DSM input TIF
        logger.info(f"[{img_name}] Got Label Image. Binarizing...")
        img = img != 0
        img = img.astype(np.uint8)

    NEAREST_SIZE_X, NEAREST_SIZE_Y = _get_resize(img, patchSize)

    logger.debug(f"[{img_name}] Info: {img.shape} {img.dtype} {img.max()} {img.min()}")
    if img.dtype == np.float32:
        logger.info("Got 4-channel RGB+DSM. Converting to uint8...")
        img = img.astype(np.uint8)

    logger.info(f"[{img_name}] Resizing to nearest X and Y")
    img = Image.fromarray(img)
    img = img.crop((0, 0, NEAREST_SIZE_X, NEAREST_SIZE_Y))
    img = np.array(img)
    logger.debug(f"[{img_name}] New Shape: {img.shape}")

    if scale != 1:
        logger.info(f"[{img_name}] Using Scale={scale}")
        newSize = np.array(img.shape[:2], dtype=np.float32) * scale
        newSize = np.ceil(newSize).astype(np.int32)
        newSize = tuple(reversed(newSize))
        img = cv2.resize(img, newSize)
        logger.debug(f"[{img_name}] New Shape: {img.shape}")

        logger.debug(f"[{img_name}] Resizing to nearest X and Y")
        NEAREST_SIZE_X, NEAREST_SIZE_Y = _get_resize(img, patchSize)
        img = cv2.resize(img, (NEAREST_SIZE_X, NEAREST_SIZE_Y))
        logger.debug(f"[{img_name}] New Shape: {img.shape}")

    w, h = img.shape[:2]
    a, b = min(w, patchSize), min(h, patchSize)

    if len(img.shape) == 2:
        logger.debug(f"[{img_name}] Adding 3rd Dimension")
        tmp = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
        for i in range(3):
            tmp[:, :, i] = img
        img = tmp
        del tmp

    stepSize = min(a, b)
    stepSize = stepSize * (1 - overlapPercent)
    stepSize = int(np.floor(stepSize))
    logger.info(
        f"[{img_name}] Patch Info: size={(a, b, img.shape[-1])}, step={stepSize}"
    )
    # cv2.imwrite(
    #     f"{patchesBase}{img_name}_scaled.png",
    #     img,
    # )

    patches_img = patchify(img, (a, b, img.shape[-1]), step=stepSize)

    logger.info(f"[{img_name}] Patchifying started... (shape={patches_img.shape})")
    with cf.ThreadPoolExecutor() as ex:
        futures = []
        for i in (t := trange(patches_img.shape[0], leave=False)):
            for j in trange(patches_img.shape[1], leave=False):
                logger.debug(f"[{img_name}] Working on Patch ({i}, {j})")
                single_patch_img = patches_img[i, j, :, :]
                single_patch_img = single_patch_img[0]

                # make sure size is same
                single_patch_img = cv2.resize(single_patch_img, (patchSize, patchSize))
                if "mask" in suffix.lower():
                    # 0-255 -> 0-1 range
                    logger.debug(f"[{img_name}] ({i}, {j}) Binarizing mask")
                    single_patch_img = (single_patch_img != 0).astype(np.uint8)

                # t.set_description_str(f'Patches ({i+1},{j+1})')
                futures.append(
                    ex.submit(
                        cv2.imwrite,
                        f"{patchesBase}{suffix}{just_img_name}-patch_{i}{j}.png",
                        single_patch_img,
                    )
                )
                t.set_description_str(f"Patches {len(futures)}")
                # cv2.imwrite(f"{patchesBase}{suffix}{just_img_name}-patch_{i}{j}.tif", single_patch_img)
                # futures.append(1)

        for f in tqdm(futures, leave=False, desc="Waiting on Patches"):
            f.result()


def _get_resize(img, patchSize):
    NEAREST_SIZE_X = (img.shape[1] // patchSize) * patchSize
    NEAREST_SIZE_Y = (img.shape[0] // patchSize) * patchSize

    if NEAREST_SIZE_X == 0:
        NEAREST_SIZE_X = img.shape[1]

    if NEAREST_SIZE_Y == 0:
        NEAREST_SIZE_Y = img.shape[0]

    return NEAREST_SIZE_X, NEAREST_SIZE_Y


def handle_multichannel(
    imgName, path, patchesBase, suffix, patchSize, scale, overlapPercent
):
    import os
    import tifffile
    import cv2
    import numpy as np
    from patchify import patchify

    import concurrent.futures as cf
    from tqdm import tqdm, trange

    logger.info(f"[{imgName}] Loading {imgName}")
    just_img_name = os.path.splitext(imgName)[0]
    img = tifffile.imread(f"{path}/{imgName}")

    # handle label img
    if (
        img.dtype == np.int32
        and img.shape[-1] != 4  # handle 4-channel RGB + DSM input TIF
    ):
        logger.info(f"[{imgName}] Got Label Image. Binarizing...")
        img = img != 0
        img = img.astype(np.uint8)

    logger.debug(f"[{imgName}] Info: {img.shape} {img.dtype} {img.max()} {img.min()}")
    if img.dtype == np.float32:
        logger.info("Got 4-channel RGB+DSM. Converting to uint8...")
        img = img.astype(np.uint8)

    if len(img.shape) == 2:
        logger.debug(f"[{imgName}] Adding 3rd Dimension")
        tmp = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
        for i in range(3):
            tmp[:, :, i] = img
        img = tmp
        del tmp
    img = crop_to(imgName, img, patchSize)

    if scale != 1:
        logger.info(f"[{imgName}] Using Scale={scale}")
        newSize = np.array(img.shape[:2], dtype=np.float32) * scale
        newSize = np.ceil(newSize).astype(np.int32)
        newSize = tuple(reversed(newSize))

        img = cv2.resize(img, newSize)
        logger.debug(f"[{imgName}] New Shape: {img.shape}")
        img = crop_to(imgName, img, patchSize)

    w, h = img.shape[:2]
    a, b = min(w, patchSize), min(h, patchSize)

    stepSize = min(a, b)
    stepSize = stepSize * (1 - overlapPercent)
    stepSize = int(np.floor(stepSize))
    logger.info(
        f"[{imgName}] Patch Info: size={(a, b, img.shape[-1])}, step={stepSize}"
    )
    patches_img = patchify(img, (a, b, img.shape[-1]), step=stepSize)

    logger.info(f"[{imgName}] Patchifying started... (shape={patches_img.shape})")
    with cf.ThreadPoolExecutor() as ex:
        futures = []
        for i in (t := trange(patches_img.shape[0], leave=False)):
            for j in trange(patches_img.shape[1], leave=False):
                single_patch_img = patches_img[i, j, :, :]
                single_patch_img = single_patch_img[0]

                # make sure size is same
                # single_patch_img = cv2.resize(single_patch_img, (patchSize, patchSize))
                assert (
                    single_patch_img.shape[0] == patchSize
                    and single_patch_img.shape[1] == patchSize
                ), (
                    f"Patch is not of shape ({patchSize}, {patchSize}). Got: {single_patch_img.shape}"
                )

                # make it channels-first
                # if (
                #     "mask" not in suffix.lower()
                #     and single_patch_img.shape[-1] != patchSize
                # ):
                #     single_patch_img = np.moveaxis(single_patch_img, -1, 0)

                logger.debug(
                    f"[{imgName}] Working on Patch ({i}, {j}), shape={single_patch_img.shape}"
                )

                if "mask" in suffix.lower():
                    logger.debug(f"[{imgName}] ({i}, {j}) Binarizing mask to (0,255)")
                    single_patch_img = (single_patch_img != 0).astype(np.uint8) * 255

                # t.set_description_str(f'Patches ({i+1},{j+1})')
                futures.append(
                    ex.submit(
                        tifffile.imwrite,
                        f"{patchesBase}{suffix}{just_img_name}-patch_{i}{j}.tif",
                        single_patch_img,
                    )
                )
                t.set_description_str(f"Patches {len(futures)}")
                # cv2.imwrite(f"{patchesBase}{suffix}{just_img_name}-patch_{i}{j}.tif", single_patch_img)
                # futures.append(1)

        for f in tqdm(futures, leave=False, desc="Waiting on Patches"):
            f.result()


def crop_to(imgName, img, patchSize):
    logger.info(f"[{imgName}] Resizing to nearest X and Y")
    NEAREST_SIZE_X, NEAREST_SIZE_Y = _get_resize(img, patchSize)
    img = img[0:NEAREST_SIZE_Y, 0:NEAREST_SIZE_X, :]
    logger.debug(f"[{imgName}] New Shape: {img.shape}")

    return img
