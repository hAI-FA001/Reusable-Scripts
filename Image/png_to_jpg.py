import os
from tqdm import tqdm
from PIL import Image
import click

Image.MAX_IMAGE_PIXELS = None


@click.command()
@click.option("--dir", "dir", required=True)
@click.option("--out", "out", required=True)
def convert(dir: str, out: str):
    assert os.path.exists(dir), "Input directory is not valid"

    if not os.path.exists(out):
        os.makedirs(out)

    for path, _, files in (pbar := tqdm(os.walk(top=dir), leave=True)):
        for f in files:
            if ".png" != f[-4:]:
                continue

            last_folder = dir.split(os.sep)[-1]
            inbetween = path[path.index(last_folder) + len(last_folder) + 1 :]
            save = f"{out}\\{inbetween}"

            if not os.path.exists(save):
                os.makedirs(save)

            save = f"{save}\\{f.replace('.png', '.jpeg')}"
            if os.path.exists(save):
                continue

            pbar.set_description(f"Converting {inbetween}\\{f}")

            im = Image.open(f"{path}/{f}")
            # im = im.convert("RGB")
            try:
                im.save(save)
            except:
                im = im.convert("RGB")
                im.save(save)


if __name__ == "__main__":
    convert()
