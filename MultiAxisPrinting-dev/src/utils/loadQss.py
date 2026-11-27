import os
from utils.globalVars import QSS_DIR


def loadQss(pathList=None):
    if pathList is None:
        return ''

    styleSheet = ''
    for path in pathList:
        with open(os.path.join(QSS_DIR, path), "r") as f:
            styleSheet += f.read()
    return styleSheet