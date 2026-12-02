"""Pixel-bounded silhouette reduction for new HLOD jobs (legacy policy is separate).

The error is symmetric Euclidean displacement of projected coverage, measured in
output pixels. Six projections also retain resolved disconnected pieces and holes.
This is a screen-space proxy quality test, not a proof of 3D topology preservation.
"""
import math
import time

import numpy as np
from PIL import Image, ImageDraw


POLICY_VERSION = 'screen-space-silhouette-v1'


def triangles(geometry):
    xyz = np.asarray(geometry.pointFloatAttribValues('P'), dtype=np.float64).reshape(-1, 3)
    indices = np.asarray([[v.point().number() for v in p.vertices()] for p in geometry.prims()], dtype=np.intp)
    if indices.ndim != 2 or indices.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Silhouette policy requires finite triangulated geometry')
    return xyz[indices]


def _distance_field(mask):
    """Exact pixel-center Euclidean distances; vectorized, with no SciPy dependency."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    h, w = mask.shape
    x = np.arange(w)
    left = np.maximum.accumulate(np.where(mask, x, -2*w), axis=1)
    right = np.minimum.accumulate(np.where(mask, x, 3*w)[:, ::-1], axis=1)[:, ::-1]
    horizontal = np.minimum(x-left, right-x).astype(np.float64)**2
    horizontal[~mask.any(axis=1)] = np.inf
    result = np.empty(mask.shape, dtype=np.float64)
    y = np.arange(h)
    for row in range(h):
        result[row] = np.sqrt(np.min(horizontal+(y-row)[:, None]**2, axis=0))
    return result


def _components(mask, minimum_area=4, enclosed=False):
    """Reference-only flood fill; tiny rasterization specks are not hard constraints."""
    h, w = mask.shape
    unseen = mask.copy()
    result = []
    for y, x in zip(*np.nonzero(mask)):
        if not unseen[y, x]:
            continue
        unseen[y, x] = False
        stack, members, touches = [(int(y), int(x))], [], False
        while stack:
            yy, xx = stack.pop()
            members.append(yy*w+xx)
            touches |= yy == 0 or xx == 0 or yy == h-1 or xx == w-1
            for ny, nx in ((yy-1, xx), (yy+1, xx), (yy, xx-1), (yy, xx+1)):
                if 0 <= ny < h and 0 <= nx < w and unseen[ny, nx]:
                    unseen[ny, nx] = False
                    stack.append((ny, nx))
        if len(members) >= minimum_area and not (enclosed and touches):
            result.append(np.asarray(members, dtype=np.intp))
    return result


def _frames(tris, pixels, tolerance, reference_extent=None):
    # Three axis views plus three oblique views catch sheets hidden in axis projections.
    bases = [np.asarray(x, dtype=float) for x in
             (((1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)))]
    for direction in ((1, 1, 1), (1, -1, 1), (1, 1, -1)):
        forward = np.asarray(direction, dtype=float)/math.sqrt(3)
        right = np.cross(forward, (0, 1, 0));right /= np.linalg.norm(right)
        bases.append(np.asarray((right, np.cross(right, forward))))
    frames = []
    border = int(math.ceil(tolerance))+3
    for basis in bases:
        projected = tris@basis.T
        lo = projected.reshape(-1, 2).min(axis=0)
        hi = projected.reshape(-1, 2).max(axis=0)
        extent = max(float((hi-lo).max()), float(reference_extent or 0), 1e-10)
        scale = pixels/extent
        size = np.maximum(1, np.ceil((hi-lo)*scale).astype(int))+border*2+1
        frames.append((basis, lo, scale, border, tuple(size)))
    return frames


def _mask(tris, frame):
    basis, origin, scale, border, size = frame
    image = Image.new('1', size)
    draw = ImageDraw.Draw(image)
    # Round consistently to pixel centers; do not truncate negative positions.
    projected = np.rint((tris@basis.T-origin)*scale+border).astype(np.int32)
    for triangle in projected:
        draw.polygon([tuple(p) for p in triangle], fill=1)
    return np.asarray(image, dtype=bool)


class SilhouetteReference:
    def __init__(self, tris, pixels=128, tolerance=2, reference_extent=None):
        if not 16 <= pixels <= 512 or not math.isfinite(tolerance) or not 0 <= tolerance <= 8:
            raise ValueError('Evaluation size must be 16..512 and contour tolerance 0..8 pixels')
        self.tolerance = float(tolerance)
        self.frames = _frames(tris, pixels, tolerance, reference_extent)
        self.references = []
        for frame in self.frames:
            mask = _mask(tris, frame)
            self.references.append((mask, _distance_field(mask), _components(mask), _components(~mask, enclosed=True)))

    def measure(self, tris):
        error, lost_components, closed_holes = 0.0, 0, 0
        for frame, (reference, distance, pieces, holes) in zip(self.frames, self.references):
            basis, origin, scale, border, size = frame
            projected = (tris@basis.T-origin)*scale+border
            if ((projected < 0).any() or (projected[:,:,0] >= size[0]).any() or
                    (projected[:,:,1] >= size[1]).any()):
                error = float('inf')
            candidate = _mask(tris, frame)
            candidate_distance = _distance_field(candidate)
            removed = float(candidate_distance[reference].max()) if reference.any() else 0.0
            added = float(distance[candidate].max()) if candidate.any() else 0.0
            error = max(error, removed, added)
            flat = candidate.ravel()
            # A resolved isolated piece or hole cannot disappear entirely merely because
            # it happens to be close to another edge. Allow edge movement within it.
            lost_components += sum(not flat[ids].any() for ids in pieces)
            closed_holes += sum(flat[ids].all() for ids in holes)
        reasons = []
        if error > self.tolerance+1e-9:reasons.append('contour_error')
        if lost_components:reasons.append('lost_projected_component')
        if closed_holes:reasons.append('closed_projected_hole')
        return {'passed':not reasons, 'maxErrorPixels':error if math.isfinite(error) else None,
                'lostComponents':int(lost_components), 'closedHoles':int(closed_holes), 'reasons':reasons}


def choose(parent, source, percentage, name, reduce, checked, evaluation_height=128,
           tolerance_pixels=2.0, level=0, maximum_triangles=None, reference_extent=None):
    """Return (node, requested_reducer_percentage, report), never hide a quality fallback.

    reference_extent is the containing chunk's longest extent in the same
    coordinate system as the input geometry (not an unrelated world-space AABB).
    If omitted, each part is evaluated at the requested pixel size on its own.
    A triangle cap is reported, never enforced by violating silhouette constraints;
    callers must retain children when withinTriangleBudget is false.
    """
    if not math.isfinite(percentage) or not 1 <= percentage <= 100 or not 0 <= level <= 32 or int(level)!=level:
        raise ValueError('Invalid reduction target or hierarchy level')
    if not math.isfinite(evaluation_height) or not 32 <= evaluation_height <= 512:
        raise ValueError('Base evaluation size must be 32..512 pixels')
    if maximum_triangles is not None and (not math.isfinite(maximum_triangles) or maximum_triangles < 0):
        raise ValueError('Triangle budget must be nonnegative')
    if reference_extent is not None and (not math.isfinite(reference_extent) or reference_extent <= 0):
        raise ValueError('reference_extent must be a positive input-space extent')
    started = time.monotonic()
    pixels = max(32, int(round(evaluation_height/(2**level))))
    high = triangles(checked(source))
    source_count = len(high)
    target = max(1, int(math.ceil(source_count*percentage/100)))
    reference = SilhouetteReference(high, pixels, tolerance_pixels, reference_extent)
    reference_seconds = time.monotonic()-started
    node = reduce(parent, source, percentage, name)
    reducer = node.inputs()[0]
    attempts = []
    best = (100.0, source_count, {'passed':True,'maxErrorPixels':0.0,'lostComponents':0,'closedHoles':0,'reasons':[]})

    def evaluate(factor):
        began = time.monotonic()
        reducer.parm('percentage').set(factor)
        geometry=checked(node)
        cooked=time.monotonic()
        candidate = triangles(geometry)
        extracted=time.monotonic()
        metrics = reference.measure(candidate)
        attempt = dict(metrics, requestedPercentage=float(factor), triangles=len(candidate),
                       actualPercentage=100*len(candidate)/max(1,source_count), cookSeconds=cooked-began,
                       extractionSeconds=extracted-cooked, qualitySeconds=time.monotonic()-extracted,
                       seconds=time.monotonic()-began)
        attempts.append(attempt)
        return attempt

    low = float(percentage)
    first = evaluate(low)
    if first['passed']:
        best = (low, first['triangles'], first)
    else:
        high_factor = low
        while high_factor < 100 and len(attempts) < 5:
            high_factor = min(100.0, max(high_factor*2, high_factor+5))
            if high_factor >= 100:
                break
            result = evaluate(high_factor)
            if result['passed']:
                best = (high_factor, result['triangles'], result)
                break
            low = high_factor
        # Search the last failing / passing bracket. Keep the safest tested mesh,
        # not an assumption that geometric error must be monotonic in triangle count.
        upper = best[0]
        while len(attempts) < 8 and upper-low > 1.0:
            middle = (low+upper)*.5
            result = evaluate(middle)
            if result['passed']:
                upper = middle
                if result['triangles'] < best[1]:best = (middle, result['triangles'], result)
            else:
                low = middle
    accepted, actual, metrics = best
    if accepted < 100:
        reducer.parm('percentage').set(accepted)
        checked(node)
        selected = node
    else:
        selected = source
    within_budget = maximum_triangles is None or actual <= maximum_triangles
    report = {'policy':POLICY_VERSION, 'part':name, 'level':level, 'targetPercentage':float(percentage),
              'sourceTriangles':source_count, 'targetTriangles':target, 'actualTriangles':actual,
              'actualPercentage':100*actual/max(1,source_count), 'reducerPercentage':accepted,
              'targetMet':actual<=target, 'evaluationPixels':pixels, 'tolerancePixels':float(tolerance_pixels),
              'referenceExtent':reference_extent, 'maxErrorPixels':metrics['maxErrorPixels'],
              'metric':'six_view_pixel_center_hausdorff', 'projectionCount':6, 'minimumFeatureAreaPixels':4,
              'referenceSeconds':reference_seconds,
              'sourceFallback':accepted>=100, 'withinTriangleBudget':within_budget,
              'reducerLimitedAtTarget':first['triangles']>target, 'qualityLimitedAtTarget':not first['passed'],
              'targetAttemptTriangles':first['triangles'], 'targetAttemptErrorPixels':first['maxErrorPixels'],
              'reason':'quality_budget_conflict' if not within_budget else 'target_met' if actual<=target else
                       'reducer_constraint' if first['passed'] and first['triangles']>target else
                       'source_required_for_quality' if accepted>=100 else 'more_triangles_required_for_quality',
              'attempts':attempts, 'seconds':time.monotonic()-started}
    print('REDUCTION: %s target %.2f%% actual %.2f%% (%d/%d triangles), error %.2f/%g px at %d px; %s' %
          (name,percentage,report['actualPercentage'],actual,source_count,report['maxErrorPixels'] or 0,
           tolerance_pixels,pixels,report['reason']),flush=True)
    return selected, accepted, report


def summarize(records):
    """Aggregate per-part records; ratio is triangle-weighted, not an average of percentages."""
    records=list(records)
    source=sum(r['sourceTriangles'] for r in records)
    target=sum(r['targetTriangles'] for r in records)
    actual=sum(r['actualTriangles'] for r in records)
    return {'policy':POLICY_VERSION, 'parts':len(records), 'sourceTriangles':source,'targetTriangles':target,
            'actualTriangles':actual,'actualPercentage':100*actual/max(1,source),
            'targetMetParts':sum(r['targetMet'] for r in records),
            'sourceFallbackParts':sum(r['sourceFallback'] for r in records),
            'reducerLimitedParts':sum(r.get('reducerLimitedAtTarget',False) for r in records),
            'qualityLimitedParts':sum(r.get('qualityLimitedAtTarget',False) for r in records),
            'triangleBudgetConflictParts':sum(not r['withinTriangleBudget'] for r in records),
            'seconds':sum(r['seconds'] for r in records),
            'maxErrorPixels':max((r['maxErrorPixels'] or 0 for r in records),default=0)}
