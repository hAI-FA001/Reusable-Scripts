import os
import click
from tqdm import tqdm
import geopandas as gpd


@click.command()
@click.option("--geo", "geo", required=True, type=str)
@click.option(
    "--output", "output", required=True, default=f"{os.getcwd()}{os.sep}outputs-geojson"
)
@click.option(
    "--to-crs", "proj", default="EPSG:4326"
)
def main(geo: str, output: str, proj: str) -> None:
    assert os.path.exists(geo), "Invalid GeoJSON Path"

    if not os.path.exists(output):
        print(f"Creating {output}")
        os.makedirs(output)

    geos = [f for f in os.listdir(geo) if f.split(".")[-1] == "geojson"]
    errors = []
    for f in (t := tqdm(geos, total=len(geos))):
        t.set_description_str(f"Processing {f}")

        path = f"{geo}{os.sep}{f}"
        save = f"{output}{os.sep}{f}"

        try:
            reprojectCRS(path, save, proj)
        except Exception as error:
            errors.append(f"{f:20}: {error}")

    if len(errors) != 0:
        print("Errors:")
        print("\n\t" + "\n\t".join(errors))


def reprojectCRS(geoPath: str, output: str, toCrs="EPSG:4326") -> None:
    ds = gpd.read_file(geoPath)
    print("\nFrom CRS:", ds.crs)
    ds = ds.to_crs(toCrs)
    print("To CRS:", ds.crs)
    ds = ds[ds.is_valid]
    ds.to_file(output, driver="GeoJSON")


if __name__ == "__main__":
    main()
