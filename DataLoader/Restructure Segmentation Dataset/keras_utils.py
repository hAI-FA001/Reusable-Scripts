def restructure_for_loaders(output, input, imagesSuffix, masksSuffix):
    from tqdm import tqdm
    import os
    import shutil
    import concurrent.futures as cf
    

    kerasBase = f"{output}data_for_keras_aug/"

    for a in ['train', 'val']:
        for b in [imagesSuffix, masksSuffix]:
            print(f'Processing {a}_{b}...')
            
            move_from = f"{input}{a}/{b}/"
            move_to = None
            if 'mask' in b.lower():
                move_to = f"{kerasBase}{a}_masks/{a}/"
            else:
                move_to = f"{kerasBase}{a}_images/{a}/"
            
            if not os.path.exists(move_to):
                os.makedirs(move_to)
            
            with cf.ThreadPoolExecutor() as ex:
                futures = []
                for img in (t := tqdm(os.listdir(move_from), leave=False)):
                    t.set_description(f"Copy {a}/{b}/{img} to {a}_{b}/{a}/{img}")
                    # shutil.copyfile(f"{move_from}{img}", f"{move_to}{img}")
                    futures.append((img, ex.submit(shutil.copyfile, f"{move_from}{img}", f"{move_to}{img}")))
                
                for img, f in (t := tqdm(futures, leave=False)):
                    t.set_description_str(f"Copying {img}")
                    f.result()

def restructure_and_split(output, train, val):
    from tqdm import tqdm
    import os
    import shutil
    import concurrent.futures as cf
    

    kerasBase = f"{output}data_for_keras_aug/"

    for a in ['train', 'val']:
        print(f'Processing {a}...')
        files = train if a == 'train' else val
        with cf.ThreadPoolExecutor() as ex:
            futures = []
            for f in (t := tqdm(files)):
                fn_ext = f[0].split('/')[-1]

                move_from_image = f[0]
                move_from_mask = f[1]
                
                move_to_image = f"{kerasBase}{a}_images/{a}"
                move_to_mask = f"{kerasBase}{a}_masks/{a}"
                
                for p in [move_to_image, move_to_mask]:
                    if not os.path.exists(p):
                        os.makedirs(p)
                
                move_to_image = f"{move_to_image}/{fn_ext}"
                move_to_mask = f"{move_to_mask}/{fn_ext}"
                
                t.set_description(f"Copy {fn_ext}")
                futures.append((fn_ext, ex.submit(shutil.copyfile, move_from_image, move_to_image)))
                futures.append((fn_ext, ex.submit(shutil.copyfile, move_from_mask, move_to_mask)))
                
            for img, f in (t := tqdm(futures, leave=False)):
                t.set_description_str(f"Waiting {img}")
                f.result()
