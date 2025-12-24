from osgeo import gdal, osr
import os


def reproject(
    input_path: str,
    output_path: str,
    target_crs_epsg: int,
):
    print("- Creating Target SRS")
    target_srs = osr.SpatialReference()
    target_srs.ImportFromEPSG(target_crs_epsg)
    target_wkt = target_srs.ExportToWkt()

    print("- Creating gdal warp options")
    options = gdal.WarpOptions(
        dstSRS=target_wkt,
        resampleAlg="near",
        xRes=None,
        yRes=None,
    )

    print("- Opening GeoTIFF for Writing")
    src_ds = gdal.Open(input_path)
    if src_ds is None:
        print(f"Could not open {input_path}")
        return

    print("- Executing gdal warp")
    dst_ds = gdal.Warp(output_path, src_ds, options=options)

    if dst_ds:
        print(
            f"Successfully reprojected {input_path} to {output_path} (EPSG:{target_crs_epsg})"
        )
        dst_ds = None
    else:
        print(f"Failed to reproject {input_path} to {output_path}")

    src_ds = None


if __name__ == "__main__":
    input = input("Enter input dir: ")
    output = input("Enter output dir: ")
    code = int(input("Enter EPSG code: "))

    for f in os.listdir(input):
        if ".tif" in f:
            print(f)
            try:
                reproject(input + os.sep + f, output + os.sep + f, code)
            except Exception as e:
                print(f"Error: {e}")
            print()
