"""HLODBuilder: Houdini 22 native reduction, UV layout and high-to-low PBR baking."""
import csv
import json
import math
import sys
import time
import subprocess
import hashlib
from pathlib import Path
import hou
from hlod_progress_io import cache_sources, publish, read_progress
import hlod_topology
import hlod_mesh_io
import hlod_reduction
import hlod_cache_identity
from hlod_channels import common_constant, write_constant_png
from uv_worker import padding_pixels


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def select_profitable_chunks(chunks):
    """Require triangle savings against the retained descendant frontier.

    Page savings alone cannot justify a higher HLOD level. Runtime additionally
    checks the current camera's source LOD and frustum-visible mesh budget.
    """
    frontier = [[] for _ in chunks]
    kept_triangles = 0
    for i, chunk in enumerate(chunks):
        children = frontier[i]
        triangles = sum(chunks[j]['triangles'] for j in children)
        pages = sum(len(chunks[j]['surfaces']) for j in children)
        chunk['childTriangles'] = triangles
        chunk['childPages'] = pages
        chunk['pages'] = len(chunk['surfaces'])
        chunk['skipped'] = bool(children and chunk['triangles'] * 100 > triangles * 85)
        if not chunk['skipped']:
            kept_triangles += chunk['triangles']
        parent = chunk['parent']
        if parent != -1:
            if not i < parent < len(chunks):
                raise ValueError('Expected child before parent in HLOD plan')
            frontier[parent].extend(children if chunk['skipped'] else [i])
    return kept_triangles


def write_benefit_report(folder, chunks):
    path = folder / 'benefit-report.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        rows = csv.writer(stream)
        rows.writerow(['分块','层级','导入决定','子块三角形','本块三角形','子块代理页','本块代理页','网格交换文件字节','烘焙贴图字节'])
        for c in chunks:
            rows.writerow([c['id'],c['level'],'沿用子块' if c['skipped'] else '保留',
                           c['childTriangles'],c['triangles'],c['childPages'],c['pages'],c['meshBytes'],c['textureBytes']])
    temporary.replace(path)


def write_reduction_summary(folder, chunks):
    levels = {}
    for chunk in chunks:
        report = chunk.get('reduction')
        if not report:continue
        row = levels.setdefault(chunk['level'],dict(level=chunk['level'],chunks=0,parts=0,
            sourceTriangles=0,targetTriangles=0,actualTriangles=0,targetMetParts=0,sourceFallbackParts=0))
        row['chunks'] += 1
        for key in ('parts','sourceTriangles','targetTriangles','actualTriangles','targetMetParts','sourceFallbackParts'):
            row[key] += report[key]
    if levels:
        publish(folder/'reduction-summary.json',{'levels':list(levels.values()),'completedChunks':len(chunks)})


def vector(v, keys):
    values = tuple(float(v[k]) for k in keys)
    if not all(math.isfinite(x) for x in values):
        raise ValueError('Non-finite mesh attribute')
    return values


def node(parent, kind, name, source=None, parms=None):
    n = parent.createNode(kind, name, exact_type_name=True)
    if source is not None:
        n.setInput(0, source)
    if parms:
        n.setParms(parms)
    return n


def checked(n):
    n.cook(force=True)
    if n.errors():
        raise RuntimeError('%s: %s' % (n.path(), n.errors()))
    return n.geometry()


def input_geometry(part, name, material=None):
    geo = hou.Geometry()
    points = {}
    # Unity exports the whole vertex buffer per submesh; omit unreferenced vertices.
    for index in sorted(set(part['triangles'])):
        if not 0 <= index < len(part['positions']):
            raise ValueError('Triangle index out of range')
        pos = part['positions'][index]
        point = geo.createPoint()
        point.setPosition(vector(pos, 'xyz'))
        points[index] = point
    uv = geo.addAttrib(hou.attribType.Vertex, 'uv', (0.0, 0.0, 0.0))
    normal = geo.addAttrib(hou.attribType.Vertex, 'N', (0.0, 1.0, 0.0))
    name_attr = geo.addAttrib(hou.attribType.Prim, 'name', '')
    indices = part['triangles']
    if len(indices) == 0 or len(indices) % 3:
        raise ValueError('Expected nonempty triangle indices')
    for start in range(0, len(indices), 3):
        poly = geo.createPolygon()
        poly.setAttribValue(name_attr, name)
        for i in indices[start:start + 3]:
            if i not in points:
                raise ValueError('Triangle index out of range')
            vertex = poly.addVertex(points[i])
            u, v = vector(part['uv'][i], 'xy')
            if material:
                u = u * material['scale']['x'] + material['offset']['x']
                v = v * material['scale']['y'] + material['offset']['y']
            vertex.setAttribValue(uv, (u, v, 0.0))
            vertex.setAttribValue(normal, vector(part['normals'][i], 'xyz'))
    return geo


def export_geometry(n, material, binary=False):
    if binary:
        import numpy as np
        geo = checked(n)
        prims = geo.prims()
        if not prims or any(len(p.vertices()) != 3 for p in prims):
            raise ValueError('Expected nonempty triangle output')
        corners = np.asarray([v.point().number() for p in prims for v in p.vertices()],dtype=np.int64)
        positions = np.frombuffer(geo.pointFloatAttribValuesAsString('P'),dtype=np.float32).reshape(-1,3)
        normals = np.frombuffer(geo.vertexFloatAttribValuesAsString('N'),dtype=np.float32).reshape(-1,3)
        uv = np.frombuffer(geo.vertexFloatAttribValuesAsString('uv'),dtype=np.float32).reshape(-1,3)
        return dict(material=material,unit=0,positions=positions[corners],normals=normals,
                    uv=uv[:,:2],triangles=np.arange(len(corners),dtype=np.uint32))
    result = {'material': material, 'unit': 0, 'positions': [], 'normals': [], 'uv': [], 'triangles': []}
    geometry = checked(n)
    for prim in geometry.prims():
        if len(prim.vertices()) != 3:
            raise ValueError('Non-triangle output from %s' % n.path())
        for vertex in prim.vertices():
            result['triangles'].append(len(result['positions']))
            result['positions'].append(dict(zip('xyz', vertex.point().position())))
            result['normals'].append(dict(zip('xyz', vertex.attribValue('N'))))
            result['uv'].append(dict(zip('xy', vertex.attribValue('uv')[:2])))
    if not result['triangles']:
        raise ValueError('Empty reduced geometry')
    return result


def reduce_part(parent, source, percentage, name):
    reduced = node(parent, 'polyreduce::2.0', name + '_reduce', source,
                   {'percentage': percentage, 'preservequads': 0})
    return node(parent, 'divide', name + '_triangles', reduced,
                {'convex': 1, 'usemaxsides': 1, 'numsides': 3})


def bake(parent, low, high, prefix, resolution, basic=True, suffix='diffuse', extension='png', gamma=2.2, edge_padding=8):
    baker = node(parent, 'labs::maps_baker::5.0', 'bake_' + suffix)
    baker.setInput(0, low)
    baker.setInput(1, high)
    # All channels explicitly assigned: Labs defaults must not silently add maps.
    for name in ('bDiffuse', 'bNormal', 'bOpacity', 'bRoughness', 'bMetallic', 'bVertexCd',
                 'bAO', 'bThickness', 'bCurvature', 'bWorldNormal', 'bHeight', 'bAlpha', 'bPos', 'usematerialid'):
        baker.parm(name).set(int(name == 'bDiffuse' or (basic and name in ('bNormal', 'bOpacity', 'bRoughness', 'bMetallic'))))
    baker.setParms({'sOutputFile': str(prefix) + '$(CHANNEL).' + extension,
                    'sDiffuse': suffix, 'fDiffuseGamma': gamma, 'fNormalGamma': 1,
                    'fRoughnessGamma': 1, 'fMetallicGamma': 1, 'edgepadding': edge_padding,
                    'bakename': 1, 'opacitytracing': 0, 'mBakeMode': 0,
                    'fMaxTraceDist': max(1.0, checked(high).boundingBox().sizevec().length()),
                    'exportlow': 0, 'exporthigh': 0})
    baker.parmTuple('i2Resolution').set((resolution, resolution))
    baker.parm('execute').pressButton()
    if baker.errors():
        raise RuntimeError(str(baker.errors()))
    names = ['diffuse', 'normal', 'opacity', 'roughness', 'metallic'] if basic else [suffix]
    for channel in names:
        output = Path(str(prefix) + channel + '.' + extension)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError('Baker did not write %s' % output)
    return baker


def build(job_path):
    started = time.time()
    folder = Path(job_path).resolve().parent
    job = json.loads(Path(job_path).read_text(encoding='utf-8-sig'))
    if job['version'] not in (1, 2) or not 1 <= job['percentage'] <= 100 or not job['parts']:
        raise ValueError('Invalid job version, percentage or empty input')
    full = job.get('mode') == 'hlod'
    resolution = job.get('resolution', 512)
    minimum_resolution = job.get('minimumAtlasResolution') or resolution
    if minimum_resolution not in (64,128,256,512,1024,2048,4096) or minimum_resolution > resolution:
        raise ValueError('Minimum atlas size must not exceed bake size')
    uv_timeout = job.get('uvTimeoutSeconds') or 120
    max_pages = job.get('maxAtlasPagesPerBucket') or 4
    if not 1 <= max_pages <= 8:
        raise ValueError('Atlas page budget must be between 1 and 8')
    if not 5 <= uv_timeout <= 600:
        raise ValueError('UV timeout must be between 5 and 600 seconds')
    worker = Path(__file__).resolve().with_name('uv_worker.py')
    compact = full and job.get('compactPages') == 1
    fingerprint,compatible,legacy,pipeline,legacy_pipeline = hlod_cache_identity.compute(job_path,job)
    protect_shape = full and job.get('silhouetteGuard',False)
    policy = int(job.get('reductionPolicy',0))
    if policy not in (0,1):raise ValueError('Unsupported reduction policy')
    if protect_shape:
        import hlod_silhouette
    ratios = {}
    constant_channels = {}
    hlod_mesh_io.load_inputs(job,folder)
    if full and '--resume-snapshot' in sys.argv:
        proof = folder/'source_steps.json'
        if proof.is_file():
            saved_input = json.loads(proof.read_text(encoding='utf-8'))
            if saved_input.get('fingerprint') not in compatible:
                raise ValueError('Saved snapshot or backend fingerprint changed; refusing to reuse this job')
        else:
            legacy = None
    recovery_file = folder/'uv_recovery.json'
    recovery = {}
    recovery_pipeline = None
    auto_classes = set()
    sizes = (64,128,256,512,1024,2048,4096)
    # Translate the persisted boolean policy only for snapshots made by the previous editor.
    def legacy_limit(enabled):
        return 512 if enabled and resolution == 256 and not job.get('minimumAtlasResolution') else resolution
    singleton_only = 'maxLocalResolution' not in job
    def validate_limit(value):
        if value not in sizes or value < resolution:
            raise ValueError('Local page maximum must be a supported size at or above base resolution')
        return value
    page_max = validate_limit(job.get('maxLocalResolution',legacy_limit(job.get('adaptiveSingletonPages')))) if full else resolution
    page_retries = {}
    def save_recovery():
        write_json(recovery_file,{'fingerprint':fingerprint,'pipeline':pipeline,'buckets':recovery,'autoClasses':sorted(auto_classes),'maxLocalResolution':page_max,'singletonOnly':singleton_only,'pageRetries':page_retries})
    if full and recovery_file.is_file():
        saved = json.loads(recovery_file.read_text('utf-8'))
        if saved.get('fingerprint') in compatible:
            recovery = saved['buckets']
            recovery_pipeline = saved.get('pipeline')
            page_retries = saved.get('pageRetries',{})
            auto_classes = set(saved.get('autoClasses',[])) & {'opaque','cutout'}
            singleton_only = saved.get('singletonOnly',singleton_only)
            page_max = max(page_max, validate_limit(saved.get('maxLocalResolution',legacy_limit(saved.get('adaptiveSingletonPages')))))
    requested = next((a.split('=',1)[1] for a in sys.argv if a.startswith('--page-size-limit=')),None)
    if full and (requested is not None or '--adaptive-singleton-pages' in sys.argv):
        if requested is not None:
            singleton_only = False
        new_limit = validate_limit(int(requested) if requested is not None else legacy_limit(True))
        page_max = max(page_max,new_limit)
        save_recovery()
    retry = next((a.split('=',1)[1] for a in sys.argv if a.startswith('--retry-uv-timeout=')),None)
    if full and retry is not None:
        import re
        state = read_progress(folder/'progress.json') or {}
        phase = state.get('phase','')
        page = re.search(r' in (L[0-9_]+)/((?:opaque|cutout)(?:_[01])*); atlas pages ',phase)
        elapsed = re.search(r'UV worker timed out after (\d+)s',phase)
        if not page or not elapsed or state.get('state')!='failed' or page[1]!=state.get('chunkId'):
            raise ValueError('No matching UV timeout to recover')
        key = page[1]+'/'+page[2]
        override = page_retries.setdefault(key,{})
        if retry == 'next':
            current = re.search(r'page size (\d+)',phase)
            size = 2*int(current[1]) if current else 2*resolution
            if size not in sizes or size>page_max:
                raise ValueError('Next page size exceeds the authorized local maximum')
            override['size'] = size
        else:
            seconds = int(retry)
            if not int(elapsed[1]) < seconds <= 600:
                raise ValueError('Retry timeout must increase the failed limit and be at most 600 seconds')
            override['seconds'] = seconds
        save_recovery()
        print('UV_TIMEOUT_RECOVERY:',key,override,flush=True)
    if full and '--expand-failed-atlas' in sys.argv:
        import re
        state = json.loads((folder/'progress.json').read_text('utf-8'))
        hit = re.search(r' in (L[0-9_]+)/((opaque|cutout)(?:_[01])*); atlas pages ([1-8])/([1-8])\.',state.get('phase',''))
        if not hit or state.get('state')!='failed' or state.get('chunkId')!=hit[1] or hit[4]!=hit[5] or int(hit[5])>=8:
            raise ValueError('No matching failed UV page to expand')
        recovery[hit[1]+'/'+hit[3]] = hit[2]
        recovery_pipeline = pipeline
        if '--expand-atlas-class' in sys.argv:
            if not any(x in state['phase'] for x in ('UV worker timed out','Zero-area UV on ')):
                raise ValueError('Task-wide page recovery requires a UV timeout or zero-area UV')
            auto_classes.add(hit[3])
        save_recovery()
        print('UV_RECOVERY: up to 8 pages for '+hit[1]+'/'+hit[3],flush=True)
    def stats(paths):
        return [[Path(x).stat().st_size, Path(x).stat().st_mtime_ns] for x in paths]
    records = {}
    def record(key, paths=(), value=True):
        records[key] = {'files':stats(paths),'value':value}
        write_json(record_path, {'fingerprint':fingerprint,'pipeline':pipeline,'records':records})
    def stored(key, paths=()):
        item = records.get(key)
        return item and all(Path(x).is_file() for x in paths) and item['files']==stats(paths) and item['value']
    def read_records(path):
        if path.is_file():
            obj = json.loads(path.read_text(encoding='utf-8'))
            if obj.get('fingerprint') in compatible:
                return obj['records']
        return {}
    if full:
        from hlod_refine import Refinement
        spatial = Refinement(folder,job['chunks'],fingerprint)
        original_ids = {c['id'] for c in job['chunks']}
        job['chunks'] = spatial.plan
        if ('--resume-snapshot' in sys.argv and requested is None and retry is None and
                '--expand-failed-atlas' not in sys.argv and spatial.bounds):
            import re
            state = read_progress(folder/'progress.json') or {}
            phase = state.get('phase','')
            failed = re.search(r' in (L[0-9_]+)/((?:opaque|cutout)(?:_[01])*); atlas pages (\d+)/(\d+)\.',phase)
            size = re.search(r'page size (\d+), local maximum (\d+)',phase)
            if (state.get('state')=='failed' and '[uv-kind=' in phase and failed and size and int(size[1])>=page_max
                    and failed[3]==failed[4] and failed[1]==state.get('chunkId')
                    and any('[uv-kind='+kind+']' in phase for kind in ('capacity','layout_collapse','timeout'))):
                index = next((i for i,c in enumerate(spatial.plan) if c['id']==failed[1]),None)
                if index is not None:
                    steps = read_records(folder/(failed[1]+'_steps.json'))
                    parts = [i for i,v in enumerate(job['parts']) if v['unit'] in spatial.plan[index]['units']
                             and bool(job['materials'][v['material']]['cutout'])==failed[2].startswith('cutout')]
                    key,*branches = failed[2].split('_')
                    for branch in branches:
                        groups = steps.get(key+'/split',{}).get('value')
                        if not groups:
                            parts = []
                            break
                        parts = groups[int(branch)]
                        key += '_'+branch
                    steps_path = folder/(failed[1]+'_steps.json')
                    saved_steps = json.loads(steps_path.read_text('utf-8')) if steps_path.is_file() else {}
                    if saved_steps.get('pipeline')==pipeline and spatial.split(index,{job['parts'][i]['unit'] for i in parts},write_json):
                        print('SPATIAL_RESUME: '+failed[1]+' -> '+', '.join(c['id'] for c in spatial.plan[index:index+2]),flush=True)
                        job['chunks'] = spatial.plan
    if full and (resolution not in (64, 128, 256, 512, 1024, 2048, 4096) or not job.get('chunks') or not job.get('materials')):
        raise ValueError('Invalid full-HLOD inputs')
    output = {'version': job['version'], 'mode': job.get('mode', 'simplify'), 'parts': [], 'chunks': [],
              'inputTriangles': sum(len(p['triangles']) // 3 for p in job['parts']), 'outputTriangles': 0, 'qualityWarnings': 0}
    def progress(phase, completed, total, chunk_id='', done_steps=0, total_steps=0):
        publish(folder / 'progress.json', {'phase': phase, 'completed': completed, 'total': total,
                   'chunkId': chunk_id, 'doneSteps': done_steps, 'totalSteps': total_steps,
                   'stepStarted': time.time(), 'state': 'complete' if phase == 'complete' else 'running'})
        print(phase, completed, '/', total, flush=True)
    hip_path = folder / ('proxy_resume.hip' if full and (folder/'proxy.hip').exists() else 'proxy.hip')
    container = hou.node('/obj').createNode('geo', 'HLODBuilder')
    sources = []
    low_sources = []
    record_path = folder / 'source_steps.json'
    records = read_records(record_path)
    topology_identity = hashlib.sha256(Path(hlod_topology.__file__).read_bytes()).hexdigest()
    next_input_update = 0.0
    for index, part in enumerate(job['parts']):
        if index+1 == len(job['parts']) or time.monotonic() >= next_input_update:
            next_input_update = time.monotonic()+.25
            progress('输入几何 %d/%d' % (index + 1, len(job['parts'])), 0, len(job.get('chunks') or sources) or 1)
        material = job['materials'][part['material']] if full else None
        source_path = folder / ('source_%d.bgeo.sc' % index)
        if not (full and stored(str(index),[source_path])):
            input_geometry(part, 'part_%d' % index, material).saveToFile(str(source_path))
            if full: record(str(index),[source_path])
        sources.append(node(container, 'file', 'source_%d' % index, parms={'file': str(source_path)}))
        if full:
            topology_path = folder / ('topology_part_%d.bgeo.sc' % index)
            topology_report = folder / ('topology_part_%d.topology.json' % index)
            topology_files = [source_path, topology_path, topology_report]
            topology_key = 'topology/'+topology_identity+'/'+str(index)
            if not stored(topology_key,topology_files) and legacy_pipeline and stored('topology/'+legacy_pipeline+'/'+str(index),topology_files):
                record(topology_key,topology_files)
            if not stored(topology_key,topology_files):
                restored, summary = hlod_topology.restore(sources[-1].geometry())
                restored.saveToFile(str(topology_path))
                write_json(topology_report,summary)
                record(topology_key,topology_files)
            low_sources.append(node(container,'file','topology_%d'%index,parms={'file':str(topology_path)}))
    if not full:
        for i, (source, part) in enumerate(zip(sources, job['parts'])):
            progress('reduce', i, len(sources))
            result = export_geometry(reduce_part(container, source, job['percentage'], 'part_%d' % i), part['material'])
            result['unit'] = part.get('unit', 0)
            output['parts'].append(result)
            output['outputTriangles'] += len(result['triangles']) // 3
    else:
        ci = 0
        while ci < len(spatial.plan):
            chunk = spatial.plan[ci]
            spatial_key = chunk['units'] if chunk['id'] not in original_ids else None
            triangles_before = output['outputTriangles']
            checkpoint = folder / (chunk['id'] + '_checkpoint.json')
            if checkpoint.exists():
                cached = json.loads(checkpoint.read_text(encoding='utf-8'))
                files = cached.get('files', [])
                if (cached.get('fingerprint') in compatible or (legacy and cached.get('fingerprint') == legacy and '--verified-legacy' in sys.argv)) and cached.get('spatialUnits') == spatial_key and files and all(Path(f['path']).is_file() and Path(f['path']).stat().st_size==f['size'] for f in files):
                    output['chunks'].append(cached['chunk'])
                    output['outputTriangles'] += cached['triangles']
                    output['qualityWarnings'] += cached.get('qualityWarnings',0)
                    if policy:write_reduction_summary(folder,output['chunks'])
                    progress('复用已完成块', ci+1, len(job['chunks']))
                    ci += 1
                    continue
            record_path = folder / (chunk['id'] + '_steps.json')
            records = read_records(record_path)
            if records and json.loads(record_path.read_text('utf-8')).get('pipeline') != pipeline:
                # Completed pages remain usable. Only their ancestor decisions must
                # survive migration, so unfinished branches can benefit from restoration.
                keep = {key for key in records if key.endswith(('/page','/reduction-report')) or key == 'spatialUnits' or
                        (legacy_pipeline and key.endswith('/reduce'))}
                for key in tuple(keep):
                    if key == 'spatialUnits':
                        continue
                    label = key.split('/')[0]
                    while '_' in label:
                        label = label.rsplit('_',1)[0]
                        keep.add(label+'/split')
                records = {key:value for key,value in records.items() if key in keep}
                print('TOPOLOGY_MIGRATION: '+chunk['id']+' retained completed pages; rebuilding unfinished UV work',flush=True)
            if spatial_key is not None and stored('spatialUnits') != spatial_key:
                records = {}
                record('spatialUnits',value=spatial_key)
            cluster = node(container, 'subnet', chunk['id'])
            chunk_warnings = 0
            chunk_triangles = 0
            chunk_result = {'id': chunk['id'], 'level': chunk['level'], 'parent': chunk['parent'], 'parts': [], 'surfaces': []}
            indices = [i for i, p in enumerate(job['parts']) if p['unit'] in chunk['units']]
            if not indices:
                raise ValueError('Empty cluster %s' % chunk['id'])
            reduction_reports = {}
            reference_extent = None
            if policy:
                boxes = [low_sources[i].geometry().boundingBox() for i in indices]
                reference_extent = max(max(b.maxvec()[a] for b in boxes)-min(b.minvec()[a] for b in boxes) for a in range(3))
            buckets = {}
            for index in indices:
                cutout = bool(job['materials'][job['parts'][index]['material']]['cutout'])
                buckets.setdefault(cutout, []).append(index)
            work = [(bucket,members,'cutout' if bucket else 'opaque') for bucket,members in buckets.items()]
            page_counts = {bucket:1 for bucket in buckets}
            for bucket_index, (bucket, members, label) in enumerate(work):
                surface_class = 'cutout' if bucket else 'opaque'
                recovery_key = chunk['id']+'/'+surface_class
                recovery_label = recovery.get(recovery_key)
                page_limit = 8 if recovery_label else max_pages
                def stage(name, step):
                    progress(label + ' / ' + name, ci, len(job['chunks']), chunk['id'], bucket_index * 8 + step, len(work) * 8)
                def split_page(groups):
                    work.extend((bucket,group,label+'_'+str(i)) for i,group in enumerate(groups))
                    page_counts[bucket]+=1
                def partition(report=None):
                    metrics = {item['name']:item for item in (report or {}).get('perPart',[])}
                    # Measured UV islands drive balancing after a layout failure.
                    # Triangle count remains the fallback for legacy recovery records.
                    loads = {i:max(1,metrics.get('part_%d'%i,{}).get('islands',len(job['parts'][i]['triangles'])//3))
                             for i in members}
                    groups=[[],[]]
                    weights=[0,0]
                    for member in sorted(members,key=lambda i:(-loads[i],i)):
                        slot=weights.index(min(weights))
                        groups[slot].append(member)
                        weights[slot]+=loads[member]
                    return groups
                groups = stored(label+'/split')
                if not groups and recovery_pipeline==pipeline and label==recovery_label and len(members)>1 and page_counts[bucket]<page_limit:
                    groups=partition()
                    record(label+'/split',value=groups)
                    print('UV_RECOVERY: split previously failed '+chunk['id']+'/'+label,flush=True)
                if groups:
                    split_page(groups)
                    stage('复用拆页决定', 2)
                    continue
                prefix = folder / (chunk['id'] + '_' + label + '_')
                page_mesh = Path(str(prefix)+('geometry.json' if compact else 'mesh.json'))
                geometry_files = hlod_mesh_io.page_files(prefix) if compact and page_mesh.is_file() else [page_mesh]
                page_files = geometry_files + [Path(str(prefix)+c) for c in ('diffuse.png','normal.png','opacity.png','roughness.png','metallic.png','occlusion.png','emission.exr')]
                if stored(label+'/page',page_files):
                    if policy:reduction_reports.update(stored(label+'/reduction-report') or {})
                    page = hlod_mesh_io.read_page(prefix) if compact else json.loads(page_mesh.read_text(encoding='utf-8'))
                    result = page['part']
                    result['material'] = len(chunk_result['surfaces'])
                    if not compact:
                        chunk_result['parts'].append(result)
                    chunk_triangles += len(result['triangles']) // 3
                    chunk_result['surfaces'].append({'prefix':prefix.as_posix(),'cutout':bucket,'resolution':page.get('resolution',resolution)})
                    chunk_warnings += int(page['warning'])
                    output['outputTriangles'] += len(result['triangles']) // 3
                    stage('复用已导出图集页',7)
                    continue
                stage('构建减面节点', 0)
                uv_prefix = folder / (chunk['id'] + '_' + label + '_uv')
                uv_input = str(uv_prefix) + '_input.bgeo.sc'
                reuse_reduce = bool(stored(label+'/reduce',[uv_input]))
                if policy and not stored(label+'/reduction-report'):reuse_reduce=False
                ao_constant = common_constant([job['materials'][job['parts'][i]['material']]['occlusion'] for i in members],constant_channels)
                low_merge = node(cluster, 'merge', label + '_low')
                high_merge = node(cluster, 'merge', label + '_high')
                ao_merge = node(cluster, 'merge', label + '_ao')
                emission_merge = node(cluster, 'merge', label + '_emission')
                for slot, index in enumerate(members):
                    material = job['materials'][job['parts'][index]['material']]
                    source = node(cluster, 'object_merge', 'in_%d' % index, parms={'objpath1': sources[index].path()})
                    low_source = node(cluster,'object_merge','restored_%d'%index,
                                      parms={'objpath1':low_sources[index].path()})
                    ratio=max(1,job['percentage']*(.5**chunk['level']))
                    key=(index,ratio)
                    if not reuse_reduce:
                        if policy:
                            key=(index,ratio,chunk['level'],reference_extent)
                            if key not in ratios:
                                reduced,accepted,detail=hlod_reduction.choose(cluster,low_source,ratio,'part_%d'%index,reduce_part,checked,
                                    evaluation_height=job.get('reductionEvaluationPixels',128),tolerance_pixels=job.get('reductionTolerancePixels',2),
                                    level=chunk['level'],reference_extent=reference_extent)
                                ratios[key]=(accepted,detail)
                            else:
                                accepted,detail=ratios[key]
                                reduced=low_source if accepted>=100 else reduce_part(cluster,low_source,accepted,'part_%d'%index)
                            reduction_reports[str(index)]=detail
                        elif protect_shape and key not in ratios:
                            reduced,ratios[key]=hlod_silhouette.choose(cluster,low_source,ratio,'part_%d'%index,reduce_part,checked)
                        else:
                            accepted=ratios.get(key,ratio)
                            reduced=low_source if protect_shape and accepted>=100 else reduce_part(cluster,low_source,accepted,'part_%d'%index)
                        low_merge.setInput(slot,reduced)
                    high = node(cluster, 'labs::quickmaterial', 'material_%d' % index, source,
                                {'basecolor_texture': material['albedo'], 'baseBump_bumpTexture': material['normal'],
                                 'rough_texture': material['roughness'], 'metallic_texture': material['metallic'],
                                 'opaccolor_texture': material['opacity'], 'rough': 1, 'metallic': 1})
                    high_merge.setInput(slot, high)
                    for name, merge in (('occlusion', ao_merge), ('emission', emission_merge)):
                        if name=='occlusion' and ao_constant is not None:continue
                        aux = node(cluster, 'labs::quickmaterial', name + '_%d' % index, source, {'basecolor_texture': material[name]})
                        merge.setInput(slot, aux)
                stage('计算减面', 1)
                if not reuse_reduce:
                    checked(low_merge).saveToFile(uv_input)
                    record(label+'/reduce',[uv_input])
                    if policy:record(label+'/reduction-report',value={str(i):reduction_reports[str(i)] for i in members})
                else:
                    stage('复用减面结果', 1)
                    if policy:reduction_reports.update(stored(label+'/reduction-report') or {})
                retry_options = page_retries.get(chunk['id']+'/'+label,{})
                page_seconds = max(uv_timeout,retry_options.get('seconds',0))
                page_size = max(stored(label+'/local-resolution') or resolution,retry_options.get('size',0))
                page_minimum = job.get('minimumAtlasResolution') or page_size
                config = {'repairThinFaces':True,'input':uv_input, 'output':str(uv_prefix)+'_output.bgeo.sc',
                          'diagnosticHip':bool(job.get('diagnosticHip')),
                          'flattened':str(uv_prefix)+'_flattened.bgeo.sc', 'report':str(uv_prefix)+'_report.json',
                          'hip':str(uv_prefix)+'.hip', 'progress':str(folder/'progress.json'),
                          'resolution':page_size, 'minimumResolution':page_minimum, 'timeoutSeconds':page_seconds}
                config_path = Path(str(uv_prefix)+'_config.json')
                write_json(config_path, config)
                uv_files = [uv_input, config['output'], config['report']]
                try:
                    if stored(label+'/uv',uv_files):
                        stage('复用 UV', 2)
                    else:
                        stage('UV 独立进程启动', 2)
                        def run_uv():
                            Path(config['report']).unlink(missing_ok=True)
                            subprocess.run([sys.executable, '-u', str(worker), str(config_path)], check=True, timeout=page_seconds)
                        while True:
                            try:
                                run_uv()
                                break
                            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as failure:
                                report_path = Path(config['report'])
                                timed_out = isinstance(failure,subprocess.TimeoutExpired)
                                issue = json.loads(report_path.read_text('utf-8')) if not timed_out and report_path.is_file() else {}
                                kind = 'timeout' if timed_out else issue.get('errorKind','unknown')
                                can_split = len(members)>1 and (page_counts[bucket]<page_limit or
                                    (page_limit==max_pages and max_pages<8 and surface_class in auto_classes))
                                if (can_split or (singleton_only and len(members)>1) or page_size >= page_max or
                                        kind not in ('timeout','capacity','layout_collapse')):
                                    raise
                                page_size *= 2
                                page_minimum = job.get('minimumAtlasResolution') or page_size
                                record(label+'/local-resolution',value=page_size)
                                config.update(resolution=page_size,minimumResolution=page_minimum)
                                write_json(config_path,config)
                                stage(f'本页 UV 重试 {page_size}（上限 {page_max}，最小成品 {page_minimum}）',2)
                        record(label+'/uv',uv_files)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                    failed_report = json.loads(Path(config['report']).read_text('utf-8')) if Path(config['report']).is_file() else {}
                    error_kind = 'timeout' if isinstance(error,subprocess.TimeoutExpired) else failed_report.get('errorKind','unknown')
                    if isinstance(error, subprocess.TimeoutExpired):
                        cause = 'UV worker timed out after %ds' % page_seconds
                    else:
                        cause = 'UV worker exited with code %d' % error.returncode
                        if Path(config['report']).is_file():
                            cause += ': ' + str(json.loads(Path(config['report']).read_text(encoding='utf-8')).get('error', 'see worker log'))
                    cause += ' [uv-kind='+error_kind+']'
                    cause += f' (page size {page_size}, local maximum {page_max}, minimum output {page_minimum})'
                    recoverable = error_kind in ('timeout','capacity','layout_collapse')
                    if (recoverable and len(members)>1 and page_counts[bucket]==max_pages and
                            page_limit==max_pages and max_pages<8 and surface_class in auto_classes):
                        recovery[recovery_key]=label
                        save_recovery()
                        page_limit=8
                        print('UV_RECOVERY_AUTO: '+recovery_key+' may use up to 8 pages: '+cause,flush=True)
                    if (recoverable and len(members)>1 and page_counts[bucket]<page_limit and
                            (page_counts[bucket]<max_pages or recoverable)):
                        groups = partition(failed_report)
                        record(label+'/split',value=groups)
                        split_page(groups)
                        print('UV_RETRY: split %s/%s into two pages; %d/%d page budget, spacing and resolution unchanged. %s' % (chunk['id'],label,page_counts[bucket],page_limit,cause),flush=True)
                        continue
                    if recoverable and spatial.bounds and (page_size >= page_max or (singleton_only and len(members)>1)):
                        failed_units = {job['parts'][member]['unit'] for member in members}
                        if spatial.split(ci,failed_units,write_json):
                            job['chunks'] = spatial.plan
                            output['outputTriangles'] = triangles_before
                            progress('空间同级细分 '+chunk['id']+' → '+spatial.plan[ci]['id']+' / '+spatial.plan[ci+1]['id'],
                                     ci,len(spatial.plan),chunk['id'])
                            break
                        cause += ' (spatial refinement: failed units confined to one indivisible child or source unit)'
                    diagnostic = config['hip'] if Path(config['hip']).is_file() else config['input']
                    raise RuntimeError('%s in %s/%s; atlas pages %d/%d. The output-size padding budget was preserved. Inspect %s and %s; completed chunks are checkpointed.' % (cause,chunk['id'],label,page_counts[bucket],page_limit,diagnostic,config['report']))
                report = json.loads(Path(config['report']).read_text(encoding='utf-8'))
                warning = any(s['subpixelIslands']>0 for s in report['sizes'] if s['resolution']==page_minimum)
                if warning:
                    chunk_warnings += 1
                packed = node(cluster, 'file', label+'_uv_cache', parms={'file':config['output']})
                low = node(cluster, 'divide', label + '_OUT', packed, {'convex': 1, 'usemaxsides': 1, 'numsides': 3})
                low.setDisplayFlag(True)
                checked(low)
                prefix = folder / (chunk['id'] + '_' + label + '_')
                stage('准备烘焙', 3)
                if job.get('diagnosticHip'):hou.hipFile.save(str(hip_path))
                def bake_step(title,step,channels,high,*args):
                    outputs = [Path(str(prefix)+c) for c in channels]
                    files = [config['output']] + outputs
                    key = label+'/'+str(step)
                    if stored(key,files):
                        stage('复用 '+title,step)
                        return
                    stage(title,step)
                    for path in outputs:
                        path.unlink(missing_ok=True)
                    dilation = max(1,math.ceil(padding_pixels(page_minimum)*page_size/page_minimum/2))
                    bake(cluster,low,high,prefix,page_size,*args,edge_padding=dilation)
                    record(key,files)
                bake_step('主 PBR 贴图烘焙',4,['diffuse.png','normal.png','opacity.png','roughness.png','metallic.png'],high_merge)
                if ao_constant is None:
                    bake_step('AO 贴图转烘焙',5,['occlusion.png'],ao_merge,False,'occlusion','png',1)
                else:
                    ao_path=Path(str(prefix)+'occlusion.png')
                    if not stored(label+'/5',[config['output'],ao_path]):
                        stage('AO 全图恒定，直接生成贴图',5)
                        write_constant_png(ao_path,page_size,ao_constant)
                        record(label+'/5',[config['output'],ao_path])
                bake_step('自发光贴图烘焙',6,['emission.exr'],emission_merge,False,'emission','exr',1)
                stage('导出代理网格', 7)
                result = export_geometry(low, len(chunk_result['surfaces']),binary=compact)
                if compact:
                    hlod_mesh_io.write_page(prefix,result,warning,page_size)
                    page_files=hlod_mesh_io.page_files(prefix)+page_files[len(geometry_files):]
                else:write_json(page_mesh,{'part':result,'warning':warning,'resolution':page_size})
                record(label+'/page',page_files)
                if not compact:
                    chunk_result['parts'].append(result)
                chunk_triangles += len(result['triangles']) // 3
                chunk_result['surfaces'].append({'prefix': str(prefix).replace('\\', '/'), 'cutout': bucket,'resolution':page_size})
                output['outputTriangles'] += len(result['triangles']) // 3
            if spatial.plan[ci]['id'] != chunk['id']:
                continue
            if policy:
                detail_path=folder/(chunk['id']+'_reduction.json')
                summary=hlod_reduction.summarize(reduction_reports.values())
                write_json(detail_path,{'summary':summary,'parts':list(reduction_reports.values())})
                chunk_result['reduction']=summary
            output['chunks'].append(chunk_result)
            if policy:write_reduction_summary(folder,output['chunks'])
            output['qualityWarnings'] += chunk_warnings
            artifacts = []
            for surface in chunk_result['surfaces']:
                channels = ['diffuse.png','normal.png','opacity.png','roughness.png','metallic.png','occlusion.png','emission.exr']
                paths=[Path(surface['prefix']+channel) for channel in channels]
                if compact:paths+=hlod_mesh_io.page_files(surface['prefix'])
                for path in paths:
                    artifacts.append({'path':str(path),'size':path.stat().st_size})
            if compact:
                chunk_result.update(triangles=chunk_triangles,
                                    meshBytes=sum(a['size'] for a in artifacts if a['path'].endswith(('geometry.json','geometry.hlmesh'))),
                                    textureBytes=sum(a['size'] for a in artifacts if not a['path'].endswith(('geometry.json','geometry.hlmesh'))))
            write_json(checkpoint, {'fingerprint':fingerprint,'spatialUnits':spatial_key,'chunk':chunk_result,'files':artifacts,
                       'triangles':chunk_triangles, 'qualityWarnings':chunk_warnings})
            progress('块完成', ci + 1, len(job['chunks']), chunk['id'], len(work)*8, len(work)*8)
            ci += 1
        if spatial.events:
            output['effectivePlan'] = spatial.plan
            for entry,node_plan in zip(output['chunks'],spatial.plan):
                if entry['id']!=node_plan['id']:
                    raise ValueError('Effective plan and chunk output disagree')
                entry['parent'] = node_plan['parent']
    if compact:
        output['compactPages'] = 1
        output['outputTriangles'] = select_profitable_chunks(output['chunks'])
        write_benefit_report(folder, output['chunks'])
    progress('保存最终工程与结果', len(output['chunks']), len(job.get('chunks') or sources))
    if not full or job.get('diagnosticHip'):hou.hipFile.save(str(hip_path))
    output['seconds'] = time.time() - started
    write_json(folder / 'result.json', output)
    progress('complete', len(job.get('chunks') or sources), len(job.get('chunks') or sources))
    print(json.dumps({'status': 'complete', 'triangles': output['outputTriangles']}), flush=True)


if __name__ == '__main__':
    try:
        import msvcrt
        lock = open(Path(sys.argv[1]).resolve().parent/'backend.lock','a+b')
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            sys.exit('任务已有 Houdini 进程在运行。')
        build(sys.argv[1])
    except Exception as error:
        path = Path(sys.argv[1]).resolve().parent / 'progress.json'
        try:
            state = read_progress(path) or {}
            state.update(state='failed', phase='failed: ' + str(error))
            publish(path, state)
        except Exception as reporting_error:
            print('Failure reporting unavailable: '+str(reporting_error),file=sys.stderr,flush=True)
        raise
