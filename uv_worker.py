"""Bounded UV generation with bulk diagnostics and recoverable flatten candidates."""
import json
import math
import sys
import time
from pathlib import Path
import hou
import numpy as np
from hlod_progress_io import publish, read_progress


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def padding_pixels(minimum_resolution):
    return min(8.0, max(2.0, minimum_resolution / 128.0))


def uv_area(prim):
    uv = [v.attribValue('uv')[:2] for v in prim.vertices()]
    return abs(sum((uv[i][0]-uv[0][0])*(uv[i+1][1]-uv[0][1]) -
                   (uv[i+1][0]-uv[0][0])*(uv[i][1]-uv[0][1])
                   for i in range(1, len(uv)-1))) * .5


def _float_values(geo, owner, name):
    attribute = getattr(geo, 'find'+owner.title()+'Attrib')(name)
    if attribute is None:
        raise ValueError('Missing '+owner+' attribute '+name)
    raw = getattr(geo, owner+'FloatAttribValuesAsString')(name, hou.numericData.Float64)
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, attribute.size())


def _face_areas(corners, values, uv=False):
    """Compute in float64 after translation, including polygon fans for diagnostics."""
    if isinstance(corners, np.ndarray):
        coords = values[corners]
        valid = np.isfinite(coords).all(axis=(1, 2))
        a, b = coords[:, 1]-coords[:, 0], coords[:, 2]-coords[:, 0]
        with np.errstate(invalid='ignore', over='ignore'):
            areas = abs(a[:, 0]*b[:, 1]-b[:, 0]*a[:, 1])*.5 if uv else np.linalg.norm(np.cross(a, b), axis=1)*.5
        return np.where(valid, areas, 0.0), valid
    areas, valid = [], []
    for indices in corners:
        coords = values[indices]
        finite = bool(np.isfinite(coords).all())
        area = 0.0
        if finite and len(coords) >= 3:
            a, b = coords[1:-1]-coords[0], coords[2:]-coords[0]
            area = float(abs(np.sum(a[:, 0]*b[:, 1]-b[:, 0]*a[:, 1]))*.5) if uv else float(np.linalg.norm(np.cross(a, b), axis=1).sum()*.5)
        areas.append(area)
        valid.append(finite)
    return np.asarray(areas), np.asarray(valid)


def _geometry_data(geo, need_uv=True):
    """Read HOM attributes in bulk; keep one topology snapshot for all checks."""
    prims = geo.prims()
    vertices = [prim.vertices() for prim in prims]
    counts = np.asarray([len(vs) for vs in vertices], dtype=np.int64)
    corners = [[v.linearNumber() for v in vs] for vs in vertices]
    if len(counts) and bool(np.all(counts == 3)):
        corners = np.asarray(corners, dtype=np.int64)
    point_ids = np.empty(int(counts.sum()), dtype=np.int64)
    for indices, vs in zip(corners, vertices):
        point_ids[indices] = [v.point().number() for v in vs]
    points = _float_values(geo, 'point', 'P')
    positions = points[point_ids]
    surfaces, valid_positions = _face_areas(corners, positions)
    names = geo.primStringAttribValues('name') if geo.findPrimAttrib('name') else ('',)*len(prims)
    name_ids = {}
    part_ids = np.asarray([name_ids.setdefault(name, len(name_ids)) for name in names], dtype=np.int64)
    data = dict(geo=geo, prims=prims, counts=counts, corners=corners, point_ids=point_ids,
                points=points, surfaces=surfaces, valid_positions=valid_positions,
                names=names, part_ids=part_ids, part_names=list(name_ids))
    if need_uv:
        uv = _float_values(geo, 'vertex', 'uv')
        areas, valid_uv = _face_areas(corners, uv[:, :2], uv=True)
        if isinstance(corners, np.ndarray):
            coords = uv[corners, :2]
            outside = valid_uv & np.any((coords < -1e-5) | (coords > 1.00001), axis=(1, 2))
        else:
            outside = np.asarray([finite and bool(np.any((uv[ids, :2] < -1e-5) | (uv[ids, :2] > 1.00001))) for ids, finite in zip(corners, valid_uv)])
        data.update(uv=uv, areas=areas, valid_uv=valid_uv, outside=outside)
    return data


def _charts(data, preserve_cuts=False):
    """Find exactly the same UV-edge connectivity as the previous diagnostic."""
    count = len(data['prims'])
    parents = list(range(count))
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    geo = data['geo']
    old_cuts = set()
    old_ids = [0]*count
    if preserve_cuts:
        group = geo.findEdgeGroup('hlod_uv_seams')
        if group:
            old_cuts = {tuple(sorted(p.number() for p in edge.points())) for edge in group.edges()}
        if geo.findPrimAttrib('hlod_uv_chart'):
            old_ids = geo.primIntAttribValues('hlod_uv_chart')
    uv = data['uv'][:, :2].tolist()
    points = data['point_ids'].tolist()
    part_ids = data['part_ids'].tolist()
    owners, physical_edges, new_cuts = {}, {}, {}
    for face_index, indices in enumerate(data['corners']):
        if not data['valid_uv'][face_index]:
            continue
        keys = [(points[i], uv[i][0], uv[i][1]) for i in indices]
        for edge_index, (a, b) in enumerate(zip(keys, keys[1:]+keys[:1])):
            if a > b:
                a, b = b, a
            key = (part_ids[face_index], old_ids[face_index], a, b)
            physical = (min(a[0], b[0]), max(a[0], b[0]))
            if preserve_cuts:
                previous = physical_edges.setdefault(physical, key)
                if previous != key:
                    new_cuts[physical] = (face_index, edge_index)
            owner = owners.get(key)
            if owner is None:
                owners[key] = [face_index, 1]
            else:
                owner[1] += 1
                if physical not in old_cuts:
                    parents[root(face_index)] = root(owner[0])
    roots = np.fromiter((root(i) for i in range(count)), dtype=np.int64, count=count)
    _, labels = np.unique(roots, return_inverse=True)
    perimeter = np.zeros(len(data['part_names']), dtype=np.float64)
    for key, (_, occurrences) in owners.items():
        if occurrences == 1:
            part, _, a, b = key
            perimeter[part] += math.hypot(a[1]-b[1], a[2]-b[2])
    return labels, perimeter, new_cuts


def _analyze(geo, data=None):
    data = data if data is not None else _geometry_data(geo)
    labels, perimeter, _ = _charts(data)
    island_count = int(labels.max()+1) if len(labels) else 0
    island_areas = np.bincount(labels, weights=data['areas'], minlength=island_count)
    island_surfaces = np.bincount(labels, weights=data['surfaces'], minlength=island_count)
    part_ids = data['part_ids']
    part_count = len(data['part_names'])
    triangles = np.bincount(part_ids, minlength=part_count)
    areas = np.bincount(part_ids, weights=data['areas'], minlength=part_count)
    first_faces = np.unique(labels, return_index=True)[1]
    islands_per_part = np.bincount(part_ids[first_faces], minlength=part_count)
    zero = np.flatnonzero(data['areas'] == 0)
    metrics = {'triangles': len(data['prims']), 'islands': island_count,
               'uvAreaSum': float(data['areas'].sum()), 'zeroAreaCount': len(zero),
               'zeroAreaFaces': zero[:32].tolist(),
               'nonFiniteCount': int((~data['valid_uv']).sum()),
               'outOfAtlasCount': int(data['outside'].sum()),
               'perPart': [{'name': name, 'triangles': int(triangles[i]), 'islands': int(islands_per_part[i]),
                            'uvArea': float(areas[i]), 'uvPerimeter': float(perimeter[i])}
                           for i, name in enumerate(data['part_names'])]}
    return metrics, np.column_stack((island_areas, island_surfaces)).tolist(), data


def uv_metrics(geo):
    metrics, islands, _ = _analyze(geo)
    return metrics, islands


def normalize_island_areas(flat_geo, data=None):
    data = data if data is not None else _geometry_data(flat_geo)
    labels, _, cuts = _charts(data, preserve_cuts=True)
    chart_count = int(labels.max()+1) if len(labels) else 0
    areas = np.bincount(labels, weights=data['areas'], minlength=chart_count)
    surfaces = np.bincount(labels, weights=data['surfaces'], minlength=chart_count)
    invalid = ~np.isfinite(areas) | ~np.isfinite(surfaces) | (areas <= 0) | (surfaces <= 0)
    if bool(np.any(invalid)):
        chart = int(np.flatnonzero(invalid)[0])
        face = int(np.flatnonzero(labels == chart)[0])
        raise ValueError('Invalid UV chart area before normalization on '+data['names'][face])
    total_uv, total_surface = float(areas.sum()), float(surfaces.sum())
    share = surfaces/total_surface if chart_count else surfaces
    scales = np.sqrt(share/areas) if chart_count else areas
    vertex_labels = np.empty(len(data['uv']), dtype=np.int64)
    for indices, label in zip(data['corners'], labels):
        vertex_labels[indices] = label
    lower, upper = np.full((chart_count, 2), np.inf), np.full((chart_count, 2), -np.inf)
    np.minimum.at(lower, vertex_labels, data['uv'][:, :2])
    np.maximum.at(upper, vertex_labels, data['uv'][:, :2])
    changes = data['uv'].copy()
    changes[:, :2] = (changes[:, :2]-(lower+upper)[vertex_labels]*.5)*scales[vertex_labels, None]
    geo = hou.Geometry()
    geo.merge(flat_geo)
    if not geo.findPrimAttrib('hlod_uv_chart'):
        geo.addAttrib(hou.attribType.Prim, 'hlod_uv_chart', 0)
    geo.setPrimIntAttribValues('hlod_uv_chart', labels.tolist())
    separators = geo.findEdgeGroup('hlod_uv_seams') or geo.createEdgeGroup('hlod_uv_seams')
    for face_index, edge_index in cuts.values():
        separators.add(geo.prim(face_index).edges()[edge_index])
    geo.setVertexFloatAttribValuesFromString('uv', changes.tobytes(), hou.numericData.Float64)
    # Measure the stored values, including the actual float32 rounding.
    stored = _float_values(geo, 'vertex', 'uv')
    after_areas, _ = _face_areas(data['corners'], stored[:, :2], uv=True)
    after = np.bincount(labels, weights=after_areas, minlength=chart_count)/share if chart_count else share
    before = (areas/total_uv)/share if chart_count else share
    return geo, {'islands': chart_count, 'islandAttribute': 'hlod_uv_chart',
                 'separatorEdges': len(separators.edges()), 'surfaceArea': total_surface,
                 'uvAreaBefore': total_uv, 'uvAreaAfter': float(after_areas.sum()),
                 'relativeAreaRatioBefore': {'min': float(before.min()) if chart_count else 1., 'max': float(before.max()) if chart_count else 1.},
                 'relativeAreaRatioAfter': {'min': float(after.min()) if chart_count else 1., 'max': float(after.max()) if chart_count else 1.},
                 'scaleMin': float(scales.min()) if chart_count else 1., 'scaleMax': float(scales.max()) if chart_count else 1.}


def repair_uv(flat_geo, bad_ids):
    geo = hou.Geometry()
    geo.merge(flat_geo)
    for slot, index in enumerate(sorted(bad_ids)):
        t = geo.prim(index)
        vs = tuple(t.vertices())
        if len(vs) != 3:
            raise ValueError('Expected a triangle for UV repair')
        pos = [tuple(v.point().position()) for v in vs]
        def sub(a, b): return tuple(x-y for x, y in zip(a, b))
        def dot(a, b): return sum(x*y for x, y in zip(a, b))
        es = [sub(pos[(i+1) % 3], pos[i]) for i in range(3)]
        i = max(range(3), key=lambda j: dot(es[j], es[j]))
        a, b, c = vs[i], vs[(i+1) % 3], vs[(i+2) % 3]
        edge, delta = es[i], sub(pos[(i+2) % 3], pos[i])
        length2 = dot(edge, edge)
        cross = tuple(edge[(k+1) % 3]*delta[(k+2) % 3] -
                      edge[(k+2) % 3]*delta[(k+1) % 3] for k in range(3))
        if not length2 or not dot(cross, cross):
            raise ValueError('Zero 3D area on ' + str(index))
        origin = -2.0 - 3.0*slot
        a.setAttribValue('uv', (origin, 0.0, 0.0))
        b.setAttribValue('uv', (origin+1.0, 0.0, 0.0))
        c.setAttribValue('uv', (origin+dot(delta, edge)/length2,
                               dot(cross, cross)**.5/length2, 0.0))
    return geo


class CandidateFailure(RuntimeError):
    pass


def run(config_path):
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    report_path = Path(cfg['report'])
    minimum = cfg['minimumResolution']
    gap = float(cfg.get('paddingPixelsAtMinimum', padding_pixels(minimum)))
    if not math.isfinite(gap) or gap <= 0 or minimum <= 0 or minimum > cfg['resolution']:
        raise ValueError('Invalid minimum output resolution or UV padding budget')
    padding = gap*cfg['resolution']/minimum
    started_total = time.monotonic()
    report = {'algorithm': 'topology-area-flatten-v4', 'workerRevision': 'candidate-repair-bulk-v1',
              'state': 'running', 'resolution': cfg['resolution'], 'minimumResolution': minimum,
              'paddingPixelsAtMinimum': gap, 'paddingAtBake': padding, 'timings': {}, 'timingTotals': {},
              'flattenMethod': 'scp', 'alignmentFallback': False, 'candidateHistory': []}
    def add_time(label, seconds):
        report['timings'][label] = seconds
        report['timingTotals'][label] = report['timingTotals'].get(label, 0.0)+seconds
    def timed(label, action):
        started = time.monotonic()
        try:
            return action()
        finally:
            add_time(label, time.monotonic()-started)
    def save_report():
        timed('IO 写诊断报告', lambda: atomic(report_path, report))
    def stage(label, error_kind):
        report.update(stage=label, stageStarted=time.time(), errorKind=error_kind)
        save_report()
        def update():
            state = read_progress(Path(cfg['progress']))
            if state is not None:
                state.update(phase=label, stepStarted=report['stageStarted'])
                publish(Path(cfg['progress']), state)
        timed('IO 进度交换', update)
        print(label, flush=True)
    def cook(node, label, error_kind):
        stage(label, error_kind)
        def operation():
            try:
                node.cook(force=True)
            except hou.Error as error:
                raise CandidateFailure(str(error)) from error
            if node.errors():
                raise CandidateFailure(str(node.errors()))
        timed(label, operation)
    def use_info(info, name, history=True):
        metrics = info['metrics']
        report[name] = metrics
        if history:
            report.setdefault(name+'History', []).append({key: metrics[key] for key in
                ('triangles', 'islands', 'uvAreaSum', 'zeroAreaCount', 'nonFiniteCount', 'outOfAtlasCount')})
        if name == 'flatten':
            report['perPart'] = metrics['perPart']
            report['paddingDiskAreaIndicator'] = metrics['islands']*math.pi*(gap/minimum/2)**2
            report['paddingIndicatorIsCapacityProof'] = False
        save_report()
    def measure(geometry, name):
        def operation():
            metrics, islands, data = _analyze(geometry)
            return {'geo': geometry, 'metrics': metrics, 'islands': islands, 'data': data}
        info = timed('UV 数据测量：'+name, operation)
        use_info(info, name)
        return info
    def save_geometry(geometry, path, label):
        timed('IO '+label, lambda: geometry.saveToFile(str(path)))
    def save_hip():
        timed('IO Houdini 诊断工程', lambda: hou.hipFile.save(cfg['hip']))
    save_report()
    try:
        container = hou.node('/obj').createNode('geo', 'HLOD_UV')
        source = container.createNode('file', 'reduced_input', exact_type_name=True)
        source.parm('file').set(cfg['input'])
        cook(source, 'UV 输入几何检查', 'input_geometry')
        source_geo = source.geometry()
        source_data = timed('UV 输入数据验证', lambda: _geometry_data(source_geo, need_uv=False))
        invalid = np.flatnonzero((source_data['counts'] != 3) | ~source_data['valid_positions'] |
                                 ~np.isfinite(source_data['surfaces']) | (source_data['surfaces'] == 0))
        triangle_count = len(source_data['prims'])
        report['input'] = {'triangles': triangle_count, 'points': len(source_data['points']),
                           'invalid3DAreaCount': len(invalid), 'invalidFaces': invalid[:32].tolist()}
        repair_limit = min(32, max(2, triangle_count//100))
        report['repairBudget'] = repair_limit
        save_report()
        if len(invalid):
            raise RuntimeError('Invalid input geometry on face %d; repair the source mesh before UV layout' % invalid[0])
        seams = container.createNode('uvautoseam', 'auto_seams', exact_type_name=True)
        seams.setInput(0, source)
        seams.setParms({'graintol': .3, 'mergethreshold': .7})
        flat = container.createNode('uvflatten::3.0', 'flatten', exact_type_name=True)
        flat.setInput(0, seams)
        flat.setParms({'seamgroup': 'seams', 'layoutseamgroup': 'seams', 'manuallayout': 1})
        layout = container.createNode('uvlayout::3.0', 'layout', exact_type_name=True)
        normalized = container.createNode('file', 'area_normalized_flatten')
        normalized_path = str(Path(cfg['flattened']).with_suffix('.area.bgeo.sc'))
        layout.setInput(0, normalized)
        layout.setParms({'padding': padding, 'resolution': 'custom', 'customresolution': cfg['resolution'],
                         'correctareas': 0, 'packincavities': 0, 'iterations': 1,
                         'useislandattr': 1, 'islandattr': 'hlod_uv_chart', 'separatoredges': 'hlod_uv_seams'})
        layout.setDisplayFlag(True)
        all_repaired = set()
        candidates = []

        def flatten(method):
            flat.parm('method').set(method)
            report['flattenMethod'] = method
            entry = {'method': method, 'state': 'unwrapping', 'repairs': []}
            report['candidateHistory'].append(entry)
            candidate = {'method': method, 'entry': entry, 'repairs': set(), 'last': None,
                         'current': None, 'original': None, 'normalized': None, 'errorKind': 'flatten_error'}
            candidates.append(candidate)
            try:
                cook(flat, 'UV Flatten ABF' if method == 'abf' else 'UV AutoSeam + Flatten', 'flatten_error')
                info = measure(flat.geometry().freeze(), 'flatten')
                candidate.update(original=info, current=info)
                entry.update(state='unwrapped', zeroAreaCount=info['metrics']['zeroAreaCount'],
                             nonFiniteCount=info['metrics']['nonFiniteCount'])
            except CandidateFailure as error:
                entry.update(state='rejected', error=str(error))
            return candidate

        def prepare_layout(candidate):
            stage('UV 岛表面积归一化', 'area_normalization')
            info = candidate['current']
            geometry, metrics = timed('UV 岛表面积归一化',
                lambda: normalize_island_areas(info['geo'], info['data']))
            metrics['seconds'] = report['timings']['UV 岛表面积归一化']
            candidate['normalized'] = geometry
            report['areaNormalization'] = metrics
            report.setdefault('areaNormalizationHistory', []).append(metrics)
            save_geometry(info['geo'], cfg['flattened'], '展开候选')
            save_geometry(geometry, normalized_path, '归一化输入')
            normalized.parm('file').set(normalized_path)
            normalized.parm('reload').pressButton()
            save_report()

        def project(candidate, bad, phase):
            bad = set(int(i) for i in bad)
            if not cfg.get('repairThinFaces') or not bad or bad.issubset(candidate['repairs']):
                return False
            if len(all_repaired | bad) > repair_limit:
                candidate['entry']['repairBudgetExceeded'] = True
                return False
            candidate['repairs'].update(bad)
            all_repaired.update(bad)
            candidate['entry']['repairs'] = sorted(candidate['repairs'])
            report['repairBudgetUsed'] = len(all_repaired)
            stage('UV 小面投影修复：'+phase, 'flatten_degenerate' if phase == 'flatten' else 'layout_collapse')
            repaired = timed('UV 小面投影修复',
                lambda: repair_uv(candidate['original']['geo'], candidate['repairs']))
            candidate['current'] = measure(repaired, 'flatten')
            return not (candidate['current']['metrics']['zeroAreaCount'] or candidate['current']['metrics']['nonFiniteCount'])

        def pack(candidate, label):
            cook(layout, label, 'layout_error')
            info = measure(layout.geometry().freeze(), 'layout')
            candidate['last'] = info
            return info['metrics']

        def attempt(candidate):
            if candidate['current'] is None:
                return False
            report['flattenMethod'] = candidate['method']
            use_info(candidate['current'], 'flatten', history=False)
            metrics = candidate['current']['metrics']
            candidate['errorKind'] = 'flatten_degenerate'
            if metrics['nonFiniteCount']:
                candidate['entry'].update(state='rejected', error='Non-finite UV in flatten candidate')
                return False
            if metrics['zeroAreaCount']:
                ids = np.flatnonzero(candidate['current']['data']['areas'] == 0)
                if not project(candidate, ids, 'flatten'):
                    candidate['entry'].update(state='rejected', error='Flatten candidate remains degenerate within the repair budget')
                    return False
            try:
                prepare_layout(candidate)
                layout.parm('axisalignislands').set(1)
                packed = pack(candidate, 'UV Layout（按最小成品间距）')
                candidate['errorKind'] = 'layout_collapse'
                if packed['zeroAreaCount']:
                    layout.parm('axisalignislands').set(0)
                    report['alignmentFallback'] = True
                    packed = pack(candidate, 'UV Layout 重试（关闭岛轴对齐）')
                # Repair the valid candidate before trying a different unwrap algorithm.
                for _ in range(2):
                    if not packed['zeroAreaCount'] or packed['nonFiniteCount']:
                        break
                    ids = np.flatnonzero(candidate['last']['data']['areas'] == 0)
                    if not project(candidate, ids, 'layout'):
                        break
                    prepare_layout(candidate)
                    packed = pack(candidate, 'UV Layout: repack repaired faces '+str(len(candidate['repairs'])))
                candidate['axisAlignment'] = layout.parm('axisalignislands').eval()
                valid = (packed['triangles'] == triangle_count and not packed['zeroAreaCount'] and
                         not packed['nonFiniteCount'] and not packed['outOfAtlasCount'])
                candidate['entry'].update(state='selected' if valid else 'rejected',
                    layoutZeroAreaCount=packed['zeroAreaCount'], errorKind=None if valid else candidate['errorKind'])
                return valid
            except CandidateFailure as error:
                candidate['entry'].update(state='rejected', error=str(error))
                candidate['errorKind'] = 'layout_error'
                return False

        scp = flatten('scp')
        selected = None
        first = scp.get('current')
        # Preserve the existing ABF-first recovery for already invalid SCP output.
        if first is None or first['metrics']['zeroAreaCount'] or first['metrics']['nonFiniteCount']:
            abf = flatten('abf')
            def flatten_score(candidate):
                info = candidate['current']
                return (info['metrics']['nonFiniteCount'], info['metrics']['zeroAreaCount']) if info else (math.inf, math.inf)
            for candidate in sorted((scp, abf), key=flatten_score):
                if attempt(candidate):
                    selected = candidate
                    break
        elif attempt(scp):
            selected = scp
        else:
            abf = flatten('abf')
            if attempt(abf):
                selected = abf
        if selected is None:
            # A failed ABF trial cannot overwrite a previously valid SCP diagnostic.
            def failed_score(candidate):
                original = candidate['original']
                if original is None:
                    return (2, math.inf)
                metrics = (candidate['last'] or candidate['current'])['metrics']
                originally_valid = not (original['metrics']['zeroAreaCount'] or original['metrics']['nonFiniteCount'])
                return (0 if originally_valid else 1, metrics['nonFiniteCount']+metrics['zeroAreaCount']+metrics['outOfAtlasCount'])
            best = min(candidates, key=failed_score)
            report['flattenMethod'] = best['method']
            report['errorKind'] = best['errorKind']
            if best['current']:
                use_info(best['current'], 'flatten', history=False)
                save_geometry(best['current']['geo'], cfg['flattened'], '失败展开候选')
            if best['last']:
                use_info(best['last'], 'layout', history=False)
            if best['normalized'] is not None:
                save_geometry(best['normalized'], normalized_path, '失败归一化输入')
                normalized.parm('file').set(normalized_path)
                normalized.parm('reload').pressButton()
                layout.parm('axisalignislands').set(best.get('axisAlignment', 0))
            info = best['last'] or best['current']
            report['reprojectedFaces'] = sorted(best['repairs'])
            if info and info['metrics']['zeroAreaCount']:
                face = int(info['metrics']['zeroAreaFaces'][0])
                raise RuntimeError('Zero-area UV on %s, face %d after bounded %s candidate recovery (%d repaired faces); the source 3D mesh passed validation' %
                    (info['data']['names'][face], face, best['method'], len(best['repairs'])))
            raise RuntimeError('No valid UV candidate after bounded SCP/ABF recovery; inspect candidateHistory')

        report.update(flattenMethod=selected['method'], selectedCandidate=selected['method'],
                      reprojectedFaces=sorted(selected['repairs']), errorKind='validation')
        use_info(selected['current'], 'flatten', history=False)
        final = selected['last']
        # Reuse the measured final geometry; no repeated HOM scans for validation or sizes.
        packed, islands = final['metrics'], final['islands']
        total_surface = sum(v[1] for v in islands)
        report.update(islands=packed['islands'], triangles=packed['triangles'], uvAreaSum=packed['uvAreaSum'],
                      sizes=[], overlapCheck='not performed; packing validity is delegated to UV Layout')
        for size in sorted(set([64, 128, 256, 512, cfg['resolution'], minimum])):
            if size > cfg['resolution']:
                continue
            small = [v for v in islands if v[0]*size*size < 1]
            report['sizes'].append({'resolution': size, 'paddingPixels': padding*size/cfg['resolution'],
                'subpixelIslands': len(small), 'subpixelSurfaceFraction': sum(v[1] for v in small)/max(total_surface, 1e-30),
                'spacingBudgetSupported': size >= minimum})
        save_geometry(final['geo'], cfg['output'], '最终 UV 网格')
        if cfg.get('diagnosticHip', False):
            save_hip()
        report.update(state='complete', errorKind=None)
        smallest = next(x for x in report['sizes'] if x['resolution'] == minimum)
        if smallest['subpixelIslands']:
            print('UV QUALITY WARNING: %d/%d islands below one pixel at %d; inspect %s before producing smaller textures.' %
                (smallest['subpixelIslands'], len(islands), minimum, report_path), flush=True)
    except Exception as error:
        report.update(state='failed', error=str(error))
        try:
            save_hip()
        except Exception as hip_error:
            report['diagnosticHipError'] = str(hip_error)
        raise
    finally:
        report['totalSeconds'] = time.monotonic()-started_total
        save_report()
    print('UV_COMPLETE '+json.dumps(report['timings']), flush=True)


if __name__ == '__main__':
    try:
        run(sys.argv[1])
    except Exception as error:
        cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
        path = Path(cfg['report'])
        report = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        report.update(state='failed', error=str(error))
        report.setdefault('errorKind', 'configuration')
        atomic(path, report)
        raise
