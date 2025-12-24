import os
import click
from tqdm import tqdm
import rioxarray as rioxr


@click.command()
@click.option("--tif", "tif", required=True, type=str)
@click.option(
    "--output", "output", required=True, default=f"{os.getcwd()}{os.sep}outputs"
)
@click.option(
    "--to-crs", "proj", default='EPSG:3857'
)
def main(tif: str, output: str, proj: str) -> None:
    assert os.path.exists(tif), "Invalid TIF Path"

    if not os.path.exists(output):
        print(f"Creating {output}")
        os.makedirs(output)

    tifs = [f for f in os.listdir(tif) if f[-4:] == ".tif"]
    errors = []
    for f in (t := tqdm(tifs, total=len(tifs))):
        t.set_description_str(f"Processing {f}")

        path = f"{tif}{os.sep}{f}"
        save = f"{output}{os.sep}{f}"

        if os.path.exists(save):
            continue

        try:
            reprojectCRS(path, save, proj)
        except Exception as error:
            errors.append(f"{f:20}: {error}")

    if len(errors) != 0:
        print("Errors:")
        print("\n\t" + "\n\t".join(errors))


def reprojectCRS(tifPath: str, output: str, toCrs="EPSG:3857") -> None:
    ds = rioxr.open_rasterio(tifPath)
    ds = ds.rio.reproject(toCrs)

    ds = ds.as_numpy()
    if hasattr(ds, "to_array"):
        ds = ds.to_array()

    if len(ds.shape) > 3:
        ds = ds[0, :, :, :]

    ds.rio.to_raster(output)


if __name__ == "__main__":
    main()
