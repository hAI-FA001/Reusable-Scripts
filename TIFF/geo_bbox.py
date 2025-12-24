import os
import json
from osgeo import gdal
import rasterio


BASE = input("Enter base dir: ")

data = {}
for tif in [
    f
    for f in os.listdir(BASE)
    if f[-4:] == ".tif"
]:
    print(tif)

    ds = gdal.Open(BASE + os.sep + tif)

    width = ds.RasterXSize
    height = ds.RasterYSize

    gt = ds.GetGeoTransform()
    print(f"- GeoTransform: {gt}")
    print(f"- WxH: {width}x{height}")

    minx = gt[0]
    miny = gt[3] + width * gt[4] + height * gt[5]
    maxx = gt[0] + width * gt[1] + height * gt[2]
    maxy = gt[3]

    data[tif] = {
        "corners": ((miny, minx), (maxy, maxx), ((maxx + minx) / 2, (maxy + miny) / 2))
    }
    print("- Data: ", data[tif])

    with rasterio.open(BASE + os.sep + tif) as src:
        print(f"- Profile: \n{src.profile}")

        meta = dict(src.profile)
        meta["crs"] = str(meta["crs"])
        data[tif]["meta"] = meta

    data[tif]["geotransform"] = gt

    wkt = ds.GetProjection()
    print(f"- Projection: {wkt}")
    data[tif]["wkt"] = wkt

    print()


with open("bbox-metadata.json", "w") as f:
    f.write(json.dumps(data))
