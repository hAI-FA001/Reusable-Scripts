from dataclasses import dataclass
from datetime import datetime
import json
from typing import Optional
import os
from PIL import Image
from PIL.TiffTags import TAGS

Image.MAX_IMAGE_PIXELS = None


@dataclass
class TiffMeta:
    modelPixelScaleTag: tuple[float, float, float]

    bitsPerSample: Optional[tuple[int, int, int, int]] = tuple()
    compression: Optional[tuple[int]] = tuple()
    dateTime: Optional[datetime] = tuple()
    extraSamples: Optional[tuple[int]] = tuple()
    gdal_metadata: Optional[tuple[str]] = tuple()
    geoAsciiParamsTag: Optional[tuple[str]] = tuple()
    imageLength: Optional[tuple[int]] = tuple()
    imageWidth: Optional[tuple[int]] = tuple()
    modelTiepointTag: Optional[tuple[float, float, float, float, float, float]] = (
        tuple()
    )
    photometricInterpretation: Optional[tuple[int]] = tuple()
    planarConfiguration: Optional[tuple[int]] = tuple()
    predictor: Optional[tuple[int]] = tuple()
    sampleFormat: Optional[tuple[int, int, int, int]] = tuple()
    samplesPerPixel: Optional[tuple[int]] = tuple()
    software: Optional[tuple[str]] = tuple()
    tileLength: Optional[tuple[int]] = tuple()
    tileWidth: Optional[tuple[int]] = tuple()


def handle_case(tag):
    # first letter lowercase
    tag = tag[0].lower() + tag[1:]
    # handle GDAL_METADATA -> gdal_metadata
    if all([t == t.upper() for t in tag[1:]]):
        tag = tag.lower()
    return tag


def main(tiffBase: str) -> None:
    info: dict[str, dict[str, int | float]] = {}
    for f in os.listdir(tiffBase):
        if f[-4:] != ".tif":
            continue

        tiffPath = f"{tiffBase}\\{f}"
        print(f"Read {f}")
        with Image.open(tiffPath) as im:
            meta = {
                handle_case(TAGS[key]): im.tag[key]
                for key in im.tag.keys()
                if key in TAGS
                and TAGS[key]
                not in ["TileOffsets", "TileByteCounts", "GeoKeyDirectoryTag"]
                and handle_case(TAGS[key]) in TiffMeta.__dataclass_fields__.keys()
            }

        try:
            meta = TiffMeta(**meta)
        except Exception as e:
            print(f"Error at {f}: {e}")
            print()
            continue

        scaleX, scaleY = meta.modelPixelScaleTag[:2]
        width, height = im.size
        horizMeters = width / scaleX
        vertMeters = height / scaleY

        areaSqMeters = horizMeters * vertMeters
        ACRES_CONVERSION_FACTOR = 0.000247105  # from Google

        print(f"Horizontal Meters per Pixel: {meta.modelPixelScaleTag[0]}")
        print(f"Vertical Meters per Pixel: {meta.modelPixelScaleTag[1]}")
        print(f"Horizontal: {horizMeters / 1000:.2f} Km")
        print(f"Vertical: {vertMeters / 1000:.2f} Km")
        print(f"Total Area: {areaSqMeters / (1000 * 1000):.2f} Sq.Km")
        print(f"Total Area (Acres): {areaSqMeters * ACRES_CONVERSION_FACTOR:.2f} Acres")
        print()

        info[f] = {
            "horiz_meters_per_pixel": meta.modelPixelScaleTag[0],
            "vert_meters_per_pixel": meta.modelPixelScaleTag[1],
            "horiz_meters": horizMeters,
            "vert_meters": vertMeters,
            "area_sq_meters": areaSqMeters,
            "area_acres": areaSqMeters * ACRES_CONVERSION_FACTOR,
        }

    print("Saving")
    with open("info_acres.json", "w") as f:
        f.write(json.dumps(info))


if __name__ == "__main__":
    main(input('Enter base dir: '))
