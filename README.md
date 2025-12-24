# Reusable Scripts
Reference codes.

## GeoTIFF
- Calculate area (square meters and acres).
- Reproject to another CRS.
- Extract datetime metadata.
- Extract bbox corners as lat/long.


## Image
- Compress PNG (useful for high-res textures).
- Conversions: PNG to JPG, TIFF to JPG or PNG.

## GeoJSON
- Reproject to another CRS.

## Earth Engine
- Download Sentinel-2 Imagery (Single Image) (For Colab)
- Conversion of L1C imagery from RGB to True Color Image

## Neural Network Conversion
- Keras to ONNX

## COCO JSON
Utility to:
- Apply COCO JSON masks to extract individual segments as images
- Apply COCO JSON masks to extract masked image
- Visualize COCO JSON segments

## Keras DataLoader
- Dataloader with Augmentation
- Dataloader that supports multi-channel TIFFs
- Script to restructure segmentation dataset for train/test split and for Keras Dataloader

## TensorFlow Training
- Learning rate schedulers:
  - Cyclic LR
  - Cosine Annealing
- Loss functions:
  - Jaccard
  - Dice+Focal
- Metrics (for segmentation):
  - Precision
  - Recall
  - F1-Score
  - Dice
  - IoU
