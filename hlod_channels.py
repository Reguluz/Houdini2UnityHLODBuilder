"""Prove uniform auxiliary maps before bypassing an otherwise redundant bake."""
from pathlib import Path
from PIL import Image


def constant_rgb(path):
    # PNG source snapshots are byte-valued data channels. Never infer EXR/HDR
    # constants from file size, a thumbnail, or only a subset of pixels.
    if Path(path).suffix.lower() != '.png':
        return None
    with Image.open(path) as source:
        image = source.convert('RGB')
        extrema = image.getextrema()
        return tuple(lo for lo, hi in extrema) if all(lo == hi for lo, hi in extrema) else None


def common_constant(paths, cache):
    values = []
    for path in paths:
        key = str(Path(path).resolve())
        if key not in cache:
            cache[key] = constant_rgb(path)
        if cache[key] is None:
            return None
        values.append(cache[key])
    return values[0] if values and all(value == values[0] for value in values) else None


def write_constant_png(path, resolution, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    Image.new('RGB', (resolution, resolution), value).save(temporary, format='PNG')
    temporary.replace(path)
