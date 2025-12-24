import os
import rasterio
import json

BASE = input("Base dir: ")
files = [f'{BASE}{os.sep}{f}' for f in os.listdir(BASE) if 'tif' in f]

data = {}
for tif in files:
    print(f'Processing {tif}')

    with rasterio.open(tif) as src:
        try:
            for tag in src.tags():
                print(f'\t{tag:20}: {src.tags()[tag]:50}')
                data[tif.split(os.sep)[-1]] = src.tags()
        except Exception:
            print('Does not have datetime information')
    print()

print('\nSaving as JSON')
with open('time-tif-meta.json', 'w') as f:
    f.write(json.dumps(data))
