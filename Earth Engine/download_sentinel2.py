import ee.batch
import geemap
import ee
import json


def load_geojson(path):
  with open(path, 'r') as f:
    return ee.FeatureCollection(json.loads(f.read()))

def load_sentinel_2(bounds: ee.geometry, date_start='2024-09-01', date_end='2024-11-30'):
    def mask_s2_clouds(image):
      qa = image.select('QA60')
      cloud_bit_mask = 1 << 10
      cirrus_bit_mask = 1 << 11

      mask = (
          qa.bitwiseAnd(cloud_bit_mask)
          .eq(0)
          .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
      )

      return image.updateMask(mask).divide(10000)

    im = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
      .filterBounds(bounds) \
      .filterDate(date_start, date_end) \
      .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 0.1)) \
      .map(mask_s2_clouds) \
      .toList(999).get(0)
    return ee.Image(im)

def group_bands(img: ee.Image):
  from pprint import PrettyPrinter

  pprinter = PrettyPrinter()
  bands = img.getInfo()['bands']
  band2name = {
      'B1': 'Aerosols',
      'B2': 'Blue',
      'B3': 'Green',
      'B4': 'Red',
      'B5': 'Red Edge 1',
      'B6': 'Red Edge 2',
      'B7': 'Red Edge 3',
      'B8': 'NIR',
      'B8A': 'Red Edge 4',
      'B9': 'Water Vapor',

      'B11': 'SWIR 1',
      'B12': 'SWIR 2',
  }
  
  dimDict = {}
  for band in bands:
    if not band['id'].lower()[0] == 'b': continue

    print(f'Working on Band {band["id"]} / {band2name[band["id"]]}')
    pprinter.pprint(band)
    print()

    dims = band['dimensions']
    strKey = str(dims[0]) + 'x' + str(dims[1])
    
    if strKey not in dimDict:
        dimDict[strKey] = []
    
    dtype = band['data_type']
    # if dtype['min'] == 0 and dtype['max'] == 65535:
    if True:
        dimDict[strKey].append(band['id'])
  
  return dimDict

def create_tasks(out, region, img, dimDict):
  out = f'out/SingleImage-{regionName}'

  tasks = []
  for key in dimDict:
    dims = dimDict[key]
    saveThese = img.select(dims)

    name = f"{regionName}_{key}_{','.join(dims)}"
    scale = saveThese.projection().nominalScale().getInfo()
    print("Creating Task: ", name)
    print("Scale: ", scale)

    task = ee.batch.Export.image.toDrive(
        image=saveThese,
        description=name,
        folder=out,
        scale=scale,
        maxPixels=1e11,
    )
    tasks.append(task)
  return tasks

def concurrent_exec(tasks, limit=5):
  import concurrent.futures as cf

  futures = set()
  with cf.ThreadPoolExecutor(max_workers=1) as e:
    for t in tasks:
      print("Submitting - Total in Queue: ", len(futures))
      if len(futures) >= limit:
        print(f'Limit [{limit}] reached Waiting for 1 task to complete..')
        completed, futures = cf.wait(futures, return_when=cf.FIRST_COMPLETED)
      futures.add(e.submit(t.start))
    for f in futures:
      print('Waiting for result...')
      print(f'Result: {f.result()}')

if __name__ == "__main__":
  import os

  geoDir = input("GeoJSON dir: ")
  regionName = input("Prefix to add (e.g. Region): ")
  crs = input("CRS (e.g. EPSG:32642): ")
  out = input("Google Drive output dir: ")

  allTasks = []
  for geoFileName in os.listdir(geoDir):
    if 'geojson' not in geoFileName: continue
    
    print('Working on ', geoFileName)
    print()

    geojson_path = f'{geoDir}/{geoFileName}'

    fc = load_geojson(geojson_path)
    roi = fc.getInfo()['features'][0]
    roi = ee.Geometry.Polygon(roi['geometry']['coordinates'], crs, False, 1, True)

    img = load_sentinel_2(roi.bounds(1))
    img = img.clip(roi)
    dimDict = group_bands(img)
    print()
    
    tasks = create_tasks(out, regionName, img, dimDict)
    allTasks.extend(tasks)

  print(f'\nCreated Total {len(allTasks)} Tasks')
  concurrent_exec(allTasks, limit=15)
