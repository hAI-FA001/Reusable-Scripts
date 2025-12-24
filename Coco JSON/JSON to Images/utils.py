import random

class MaskInfo:
    def __init__(self, bbox, poly: list[tuple[float]], labelId: int):
        self.bbox = bbox
        self.poly = poly
        self.labelId = labelId

class AnnotationInfo:
    def __init__(self, imgFilePath: str, imgId: int, maskList: list[MaskInfo]):
        self.imgFilePath = imgFilePath
        self.imgId = imgId
        self.maskList = maskList


def generateRandomRGBA(mix=None, mixPercent=0.0):
    red = random.randint(0, 255)
    green = random.randint(0, 255)
    blue = random.randint(0, 255)

    if mix is not None:
        red = (1-mixPercent)*red + mixPercent*mix[0]
        green = (1-mixPercent)*green + mixPercent*mix[1]
        blue = (1-mixPercent)*blue + mixPercent*mix[2]

    return [red / 255, green / 255, blue / 255, 1]
