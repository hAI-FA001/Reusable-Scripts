import os
import json
import click

from utils import AnnotationInfo, MaskInfo
from logging_cls import Logger
from core import extract_images, plot_annotations


@click.command()
@click.option('--annotation-path', 'annotationPath', required=True)
@click.option('--input', 'inputImage', required=True)
@click.option('--output-folder', 'outputImageBasePath', required=True)
@click.option('--output-ext', 'outputExt', default='.tif')
@click.option('--process-filter', 'processFilter', default='')
@click.option('--verbose', 'verbose', default=False)
@click.option('--visualize', 'visualize_segments', default=False)
@click.option('--resize-width', 'resizeWidth', default=-1)
@click.option('--resize-height', 'resizeHeight', default=-1)
@click.option("--mask-entire-image", "maskEntireImage", default=False)
@click.option("--extract-individual-segment", "extractIndividualSegment", default=False)
@click.option("--gen-label-mask", "genLabelMask", default=False)
@click.option("--label-keyword", "labelKeyword")
def extract(annotationPath: str, inputImage: str, outputImageBasePath: str, outputExt: str, processFilter: str, verbose: bool, visualize_segments: bool,
            resizeWidth: int, resizeHeight: int,
            maskEntireImage: bool, extractIndividualSegment: bool, genLabelMask: bool,
            labelKeyword: str):
    annotations = None
    Logger.info(f"Reading coco json from {annotationPath}")
    with open(annotationPath, 'r') as jsonFile:
        annotations = json.loads(jsonFile.read())

    annotationInfoList: list[AnnotationInfo] = []
    Logger.info(f"Loading annotations")
    targetLabelID = [cat['id'] for cat in annotations['categories'] if labelKeyword.lower() in cat['name'].lower()][0]
    for annotationInfo in annotations['images']:
        Logger.info(f"Annotation Info: {annotationInfo}")
        imgName, ext = os.path.splitext(annotationInfo['file_name'])
        imgId = annotationInfo['id']

        if not processFilter in imgName:
            Logger.info(f"Filter {processFilter} is not found, skipping...")
            continue

        all_segments = []
        if verbose:
            Logger.info(f"Loading masks ({len(annotations['annotations'])} found for \"{imgName}\")")
        for maskInfo in annotations['annotations']:
            if maskInfo['image_id'] != imgId:
                continue

            if maskInfo['category_id'] != targetLabelID: continue
            labelId = int(maskInfo['category_id'])
            
            coco_polys = maskInfo['segmentation'][0]
            coco_bbox = maskInfo['bbox']

            poly = [(coco_polys[idx], coco_polys[idx+1]) for idx in range(0, len(coco_polys), 2)]
            all_segments.append(MaskInfo(coco_bbox, poly, labelId))

        Logger.info(f"Loaded annotations for \"{imgName}\"")
        annotationInfoList.append(AnnotationInfo(inputImage, imgId, all_segments))

    if visualize_segments:
        plot_annotations(annotationInfoList, alpha=0.5, verbose=verbose)

    if len(annotationInfoList) == 0:
        Logger.warning("No annotations found. Extraction will stop")
    else:
        Logger.info("Starting extraction")
        extract_images(outputImageBasePath, outputExt, annotationInfoList, verbose=verbose,
                    maskEntireImage=maskEntireImage, extractIndividualSegment=extractIndividualSegment,
                    resizeHeight=resizeHeight, resizeWidth=resizeWidth,
                    genLabelMask=genLabelMask)
        Logger.info("Extraction done")

if __name__ == "__main__":
    extract()
