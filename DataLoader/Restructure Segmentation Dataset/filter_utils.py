def filter_useless(patchesBase, imagesSuffix, masksSuffix, filterPercent):
    import os
    import cv2
    import numpy as np
    from tqdm import tqdm

    base = f"{patchesBase}images_with_useful_info/"

    if not os.path.exists(f"{base}{imagesSuffix}"):
        os.makedirs(f"{base}{imagesSuffix}")

    if not os.path.exists(f"{base}{masksSuffix}"):
        os.makedirs(f"{base}{masksSuffix}")

    train_img_dir = f"{patchesBase}{imagesSuffix}"
    train_mask_dir = f"{patchesBase}{masksSuffix}"

    img_list = os.listdir(train_img_dir)
    mask_list = os.listdir(train_mask_dir)

    num_images = len(img_list)
    useless = 0
    for i in (pbar := tqdm(range(num_images), leave=True)):
        img_name = img_list[i]
        mask_name = mask_list[i]

        imgPatchNum = img_name.split("-patch_")[-1].split(".")[0]
        maskPatchNum = mask_name.split("-patch_")[-1].split(".")[0]

        if int(imgPatchNum) != int(maskPatchNum):
            raise Exception(
                f"Patch Number Mismatch Error: Image is {imgPatchNum} but Mask is {maskPatchNum}"
            )

        pbar.set_description(f"Processing {img_name}")

        tmp_mask = cv2.imread(f"{train_mask_dir}{mask_name}")

        val_mask, counts_mask = np.unique(
            tmp_mask.reshape((-1, 3)), return_counts=True, axis=0
        )
        if 1 - (counts_mask[0] / counts_mask.sum()) >= filterPercent:
            # if np.any(tmp_img != 0) and (val_mask.shape[0] > 1 or np.any(val_mask != 0)):
            tmp_img = cv2.imread(f"{train_img_dir}{img_name}", cv2.IMREAD_UNCHANGED)

            if tmp_img[:, :, :3].sum() == 0:
                useless += 1
                continue

            cv2.imwrite(f"{base}{imagesSuffix}{img_name}", tmp_img)
            cv2.imwrite(f"{base}{masksSuffix}{mask_name}", tmp_mask)
        else:
            useless += 1

    print(f"Total useful images: {num_images - useless}")
    print(f"Total useless images: {useless}")

    return base


def filter_images(patchesBase, imagesSuffix, masksSuffix, filterPercent):
    import os
    from tqdm import tqdm
    import concurrent.futures as cf

    train_img_dir = f"{patchesBase}{imagesSuffix}"
    train_mask_dir = f"{patchesBase}{masksSuffix}"

    img_list = os.listdir(train_img_dir)
    mask_list = os.listdir(train_mask_dir)

    num_images = len(img_list)
    useful = []
    with cf.ThreadPoolExecutor() as ex:
        futures = []
        for i in (t := tqdm(range(num_images), leave=True, total=num_images)):
            img_name = img_list[i]
            mask_name = mask_list[i]

            imgPatchNum = img_name.split("-patch_")[-1].split(".")[0]
            maskPatchNum = mask_name.split("-patch_")[-1].split(".")[0]

            if int(imgPatchNum) != int(maskPatchNum):
                raise Exception(
                    f"Patch Number Mismatch Error: Image is {imgPatchNum} but Mask is {maskPatchNum}"
                )

            t.set_description(f"Processing {img_name}")
            futures.append(
                (
                    img_name,
                    ex.submit(
                        _filter,
                        f"{train_mask_dir}{mask_name}",
                        f"{train_img_dir}{img_name}",
                        filterPercent,
                    ),
                )
            )

        for i, (img_name, f) in (
            t := tqdm(enumerate(futures, start=1), total=len(futures))
        ):
            t.set_description_str(f"Waiting on Task #{i} [{img_name}]")
            res = f.result()
            if res is not None:
                useful.append(res)

    print(f"Total useful images: {len(useful)}")
    print(f"Total useless images: {num_images - len(useful)}")

    return useful


def _filter(mask, image, filterPercent):
    import cv2
    import tifffile
    import numpy as np

    tmp_mask = cv2.imread(mask)
    _, counts_mask = np.unique(tmp_mask.reshape((-1, 3)), return_counts=True, axis=0)
    del tmp_mask
    if 1 - (counts_mask[0] / counts_mask.sum()) >= filterPercent:
        del counts_mask

        tmp_img = tifffile.imread(image)

        if tmp_img[:, :, :3].sum() == 0:
            return None
        del tmp_img

        return (image, mask)

    return None
