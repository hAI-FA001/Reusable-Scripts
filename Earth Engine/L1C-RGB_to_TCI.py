import os

import cv2
import numpy as np


def parse_datetime(fn):
    dt = fn.split(os.sep)[-1].split("_")[0]
    ymd = dt.split("-")
    ymd = [int(a) for a in ymd]
    return ymd


def parse_bandnum(fn):
    band = fn.split(os.sep)[-1].split("_")[1]
    band = band.upper()
    return 2 if band == "B" else 1 if band == "R" else 0

def make_fn():
    maxR = 3.0  #  max reflectance
    midR = 0.13
    sat = 1.3
    gamma = 2.3

    #  remove the minimum Rayleigh scattering (check the Himalayas)
    ray = {"r": 0.013, "g": 0.024, "b": 0.041}


    def evaluatePixel(smp):
        rgbLin = satEnh(
            sAdj(smp["B04"] - ray["r"]),
            sAdj(smp["B03"] - ray["g"]),
            sAdj(smp["B02"] - ray["b"]),
        )
        return [sRGB(rgbLin[0]), sRGB(rgbLin[1]), sRGB(rgbLin[2]), smp.dataMask]


    sAdj = lambda a: adjGamma(adj(a, midR, 1, maxR))

    gOff = 0.01
    gOffPow = gOff**gamma
    gOffRange = (1 + gOff) ** gamma - gOffPow

    adjGamma = lambda b: (((b + gOff) ** gamma) - gOffPow) / gOffRange

    #  Saturation enhancement
    def satEnh(r, g, b):
        avgS = (r + g + b) / 3.0 * (1 - sat)
        return [clip(avgS + r * sat), clip(avgS + g * sat), clip(avgS + b * sat)]

    # clip = lambda s: 0 if s < 0 else 1 if s > 1 else s
    def clip(s):
        s[s < 0] = 0
        s[s > 1] = 1
        return s

    # contrast enhancement with highlight compression
    def adj(a, tx, ty, maxC):
        ar = clip(a / maxC)
        return (
            ar * (ar * (tx / maxC + ty - 1) - ty) / (ar * (2 * tx / maxC - 1) - tx / maxC)
        )

    # sRGB = lambda c: 12.92 * c if c <= 0.0031308 else (1.055 * (c**0.41666666666) - 0.055)
    def sRGB(c):
        A = 12.92 * c
        B = 1.055 * (c**0.41666666666) - 0.055

        mask = c <= 0.0031308

        return (mask * A) + ((1 - mask) * B)

    return satEnh, ray, sAdj, sRGB

def make_tci(RGB):
    satEnh, ray, sAdj, sRGB = make_fn()

    for i, b in enumerate("rgb"):
        RGB[..., i] = RGB[..., i] - ray[b]
        RGB[..., i] = sAdj(RGB[..., i])

    RGB = satEnh(RGB[..., 0], RGB[..., 1], RGB[..., 2])
    RGB = [sRGB(a) for a in RGB]
    RGB = [a[..., None] for a in RGB]
    RGB = np.concatenate(RGB, axis=-1)

    return RGB


base = input("Input base dir: ")
out = input("Output dir: ")

for field in os.listdir(base):
    print(f"Processing {field}")

    fn = os.sep.join([base, field])
    out_fn = os.sep.join([out, field])
    os.makedirs(out, exist_ok=True)

    RGB = cv2.imread(fn, cv2.IMREAD_UNCHANGED)
    RGB = RGB / 10243  # empirical threshold
    assert RGB.max() <= 1, f"Found RGB Max > 1: {RGB.max() * 10243}"
    assert RGB.min() >= 0, f"Found RGB Min < 0: {RGB.min()}"

    TCI = make_tci(RGB)
    assert TCI.max() <= 1, f"Found TCI Max > 1: {TCI.max()}"
    assert TCI.min() >= 0, f"Found TCI Min < 0: {TCI.min()}"

    TCI = TCI * 255
    TCI = TCI.astype(np.uint8)
    TCI = TCI[..., ::-1]
    cv2.imwrite(out_fn, TCI)

    print("-" * 50)
    print()
