import os
import shutil
from PIL import Image



path = input("Enter base path: ")


for folder in os.listdir(path):
    for f in os.listdir(f"{path}/{folder}"):
        if os.path.isdir(f): continue
        print(f"Processing {f}")
        
        full = f"{path}/{folder}/{f}"
        out = f"{path}/{folder}/Compressed"
        if not os.path.exists(out): os.makedirs(out)
        out = f"{path}/{folder}/Compressed/{f}"

        if f[-4:] == '.png':
            im = Image.open(full)
            im.thumbnail((1024,1024))
            im.save(out)
            print(f"Saved to {out}")
        else:
            print(f"Moving to {out}")
            shutil.copyfile(full, out)
    print()
