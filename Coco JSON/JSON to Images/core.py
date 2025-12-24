import os
import cv2
    

from utils import AnnotationInfo, generateRandomRGBA
from logging_cls import Logger


def plot_annotations(annotationInfoList: list[AnnotationInfo], alpha=0.25, verbose=False, **kwargs):
    import matplotlib.pyplot as plt
    import matplotlib.patches as pat


    _, axes = plt.subplots(1, len(annotationInfoList), **kwargs)

    for ax, annotationInfo in zip(axes.ravel(), annotationInfoList):
        imgName, _ = os.path.splitext(annotationInfo.imgFilePath)
        imgName = imgName.split('/')[-1]
        Logger.info(f"Plotting {imgName}")

        img = cv2.imread(annotationInfo.imgFilePath)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        ax.imshow(img)
        ax.axis('off')

        total = len(annotationInfo.maskList)
        for idx, maskInfo in enumerate(annotationInfo.maskList):
            if verbose:
                Logger.info(f"Highlighting segment {idx+1:5} / {total}")

            color = generateRandomRGBA()
            color[-1] = alpha
            poly = pat.Polygon(maskInfo.poly, closed=True, fill=True, edgecolor=color, facecolor=color)
            
            ax.add_patch(poly)

    plt.tight_layout()
    plt.show()

def extract_images(baseOutputPath: str, outputExt: str, annotationInfoList: list[AnnotationInfo], verbose=False,
                maskEntireImage=True, extractIndividualSegment=False,
                resizeWidth=-1, resizeHeight=-1,
                genLabelMask=False
            ):
    import numpy as np


    maskedImageBasePath = f"{baseOutputPath}"
    individualSegmentBasePath = f"{baseOutputPath}Individual-Segments/"
    

    def make_dirs():
        if not os.path.isdir(maskedImageBasePath):
            Logger.info(f"Creating {maskedImageBasePath}")
            os.makedirs(maskedImageBasePath)
        elif verbose:
            Logger.info(f"Found output path {maskedImageBasePath}")

        if extractIndividualSegment:
            if not os.path.isdir(individualSegmentBasePath):
                Logger.info(f"Creating {individualSegmentBasePath}")
                os.makedirs(individualSegmentBasePath)
            elif verbose:
                Logger.info(f"Found output path {individualSegmentBasePath}")

    make_dirs()

    for annotationInfo in annotationInfoList:
        fname, _ = os.path.splitext(annotationInfo.imgFilePath)
        img_name = fname.split('/')[-1]
        
        Logger.info(f"Working on {img_name} at {annotationInfo.imgFilePath}...")

        img = cv2.imread(annotationInfo.imgFilePath, cv2.IMREAD_UNCHANGED)
        if len(img.shape) > 2 and img.shape[-1] > 3:
            Logger.warning(f"Found image with {img.shape[-1]} channels, only keeping first 3...")
            img = img[:,:,:3]
        
        og_shape = img.shape[:2]
        if resizeWidth != -1 and resizeHeight != -1:
            Logger.info(f"Resizing to ({resizeHeight},{resizeWidth})")
            img = cv2.resize(img, (resizeHeight, resizeWidth))
        
        
        entireMask = np.zeros(img.shape[:2], dtype=np.uint8)
        labelMask = np.zeros(img.shape[:2], dtype=np.int32)
        total = len(annotationInfo.maskList)
        for idx, maskInfo in enumerate(annotationInfo.maskList):
            if verbose:
                Logger.info(f"Working on segment {idx+1:5} / {total}")

            np_polys = np.array(maskInfo.poly + [maskInfo.poly[0]], dtype=np.float32)
            
            if maskEntireImage:
                entireMask = cv2.fillPoly(entireMask.astype(np.int32), [np_polys.astype(np.int32)], (255,255,255))
            
            if genLabelMask:
                labelMask = cv2.fillPoly(labelMask, [np_polys.astype(np.int32)], (idx+1,idx+1,idx+1))
            
            if not extractIndividualSegment:
                if verbose:
                    Logger.info("\"extractIndividualSegment\" is False, skipping...")
                continue
            if verbose:
                Logger.info(f"Extracting segment with Label {maskInfo.labelId}")


            rect = cv2.boundingRect(np_polys)
            x,y,w,h = rect
            segment = img[y:y+h, x:x+w].copy()

            relative_polys = np_polys - np_polys.min(axis=0)
            relative_polys = relative_polys.astype(np.int32)
            mask = np.zeros(segment.shape[:2], dtype=np.uint8)
            cv2.drawContours(mask, [relative_polys], -1, (255,255,255), -1, cv2.LINE_AA)
            dst = cv2.bitwise_and(segment, segment, mask=mask)

            dst_path = f"{individualSegmentBasePath}{img_name}-{idx:03}{outputExt}"
            if verbose:
                Logger.info(f"Writing segment {idx+1:5} to {dst_path}")
            cv2.imwrite(dst_path, dst)
            Logger.info(f"Wrote segment {idx+1:5} to {dst_path}")
    
        if genLabelMask:
            cv2.imwrite(f"{maskedImageBasePath}{img_name}_labelled{outputExt}", labelMask)

        if not maskEntireImage:
            if verbose:
                Logger.info("\"maskEntireImage\" is False, skipping...")
            continue

        if verbose:
            Logger.info(f"Masking {img_name}")

        normalizedEntireMask = entireMask / entireMask.max()
        if img.shape[-1] == 3:
            normalizedEntireMask = normalizedEntireMask[:,:,np.newaxis]
        # masked_img = img * normalizedEntireMask
        masked_img = normalizedEntireMask
        masked_img = masked_img.astype(np.uint8)*255

        # Logger.info(f"Resizing from {masked_img.shape} to {og_shape}")
        # masked_img = cv2.resize(masked_img, og_shape)
        
        dst_path = f"{maskedImageBasePath}{img_name}_masked{outputExt}"
        if verbose:
            Logger.info(f"Writing masked image to {dst_path}")
        cv2.imwrite(dst_path, masked_img)
        Logger.info(f"Wrote masked image to {dst_path}")
