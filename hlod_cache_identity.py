"""Input identity and explicit compatibility for completed v4 checkpoints."""
import hashlib
from pathlib import Path
from hlod_progress_io import cache_sources
import hlod_mesh_io
import hlod_topology

def compute(job_path,job):
    folder = Path(job_path).resolve().parent
    full = job.get('mode') == 'hlod'
    worker = Path(__file__).resolve().with_name('uv_worker.py')
    base = hashlib.sha256()
    with Path(job_path).open('rb') as stream:
        for data in iter(lambda: stream.read(1 << 20), b''):
            base.update(data)
    compact = full and job.get('compactPages') == 1
    builder = Path(__file__).with_name('build_proxy.py')
    identity_worker = worker
    legacy_pipeline = None
    stable = job.get('cacheIdentity') == 2
    if full and job.get('topologyPolicy') and not stable:
        builder = builder.with_name('resume_v9_builder.txt')
        identity_worker = worker.with_name('uv_layout_v4_worker.txt')
        expected = ('cb51f7bd48ffd05ffcf7a8bc93f5200374d6257c215cda92df5a38451f5dc1ed','b619ff275d8394cb57260489f864548a012e6367e592a91ee30dcbb7b97d7644')
        if tuple(hashlib.sha256(x.read_bytes()).hexdigest() for x in (builder,identity_worker)) != expected:
            raise ValueError('V4 cache identity snapshots do not match the installed release')
        legacy_pipeline = hashlib.sha256(builder.read_bytes()+identity_worker.read_bytes()+
                                         Path(__file__).with_name('hlod_topology.py').read_bytes()).hexdigest()

    if full and not job.get('topologyPolicy'):
        identity_worker = worker.with_name('uv_layout_v3_worker.txt')
        if hashlib.sha256(identity_worker.read_bytes()).hexdigest() != 'a317e23389564693167db4fb9254fc8956f880c14884a7f3ccfc19bcf692e0a0':
            raise ValueError('Topology migration worker snapshot mismatch')
        if compact and job.get('spatialRefinement'):
            builder = builder.with_name('resume_v8_builder.txt')
            if hashlib.sha256(builder.read_bytes()).hexdigest() != '01781c9ea93a89d98fee698e54cf4cccee106d4edcc2b82ec1293f4d43f6fae8':
                raise ValueError('Topology migration builder snapshot mismatch')
    if not job.get('topologyPolicy') and compact and job.get('pageTimeoutRecovery') and not job.get('spatialRefinement'):
        builder = builder.with_name('resume_v7_builder.txt')
        if hashlib.sha256(builder.read_bytes()).hexdigest() != '4e5d24d53b9d8be4b912292431dba5f916963420d62ec28831bbb03238aebb8f':
            raise ValueError('Timeout recovery snapshot compatibility file mismatch')
    if not job.get('topologyPolicy') and compact and 'maxLocalResolution' in job and not job.get('pageTimeoutRecovery'):
        builder = builder.with_name('resume_v6_builder.txt')
        if hashlib.sha256(builder.read_bytes()).hexdigest() != 'b39291a6e34d57f50fb42f9a918f2e022ff675110e0be500caa918ecf47823d4':
            raise ValueError('Page policy snapshot compatibility file mismatch')
    if not job.get('topologyPolicy') and compact and 'maxLocalResolution' not in job and 'adaptiveSingletonPages' in job:
        builder = builder.with_name('resume_v5_builder.txt')
        if hashlib.sha256(builder.read_bytes()).hexdigest() != 'df74d615458ff459c513e19f9c2cbb518070bddfb3a21cb2636ff99e80287dd3':
            raise ValueError('Adaptive snapshot compatibility file mismatch')
    if not job.get('topologyPolicy') and compact and 'maxLocalResolution' not in job and 'adaptiveSingletonPages' not in job:
        builder = builder.with_name('resume_v4_builder.txt')
        if hashlib.sha256(builder.read_bytes()).hexdigest() != '2e9c6775dba73366e1e19046ce057309d5bda892b3c87f17df0d3673e0a1f109':
            raise ValueError('Compact snapshot compatibility file mismatch')
    if not job.get('topologyPolicy') and full and not compact:
        # Old snapshots retain the byte identity used by the original geometry pipeline.
        builder = builder.with_name('resume_v3_builder.txt')
        if hashlib.sha256(builder.read_bytes()).hexdigest() != '60700ec72f1a290ce3c03350660302ac203f4906322130a3b2e189912779959b':
            raise ValueError('Legacy cache compatibility file mismatch')
    builder_bytes,worker_bytes = cache_sources(builder,identity_worker)
    legacy = None
    previous = Path(__file__).with_name('legacy_build_proxy.txt')
    if full and previous.is_file() and hashlib.sha256(previous.read_bytes()).hexdigest() == '9b1bef6f53466bd4ed1f8629bb259c4403416bf86bb1f53a5bd2fc25c8668192' and hashlib.sha256(worker_bytes).hexdigest() == 'da5e762ba35728268db95206947e90eb64e3c2d3edffcf1fdc0a30ff75427e88':
        compatible = base.copy()
        compatible.update(previous.read_bytes())
        compatible.update(worker_bytes)
        legacy = compatible.hexdigest()
    prior_builder = Path(__file__).with_name('resume_v1_builder.txt')
    prior = None
    if full and prior_builder.exists() and hashlib.sha256(prior_builder.read_bytes()).hexdigest() == 'e2377cdc2b1b93aecce6a02cfa4a9ae57b373c4373595bcf8649d70d4f355e1e':
        prior = base.copy()
        prior.update(prior_builder.read_bytes())
        prior.update(worker_bytes)
    if not stable: base.update(builder_bytes)
    if full:
        if not stable: base.update(worker_bytes)
        for path in sorted({m[k] for m in job['materials'] for k in ('albedo','normal','roughness','metallic','opacity','occlusion','emission')}):
            digest = hashlib.sha256(Path(path).read_bytes()).digest()
            base.update(digest)
            if prior: prior.update(digest)
    protect_shape=full and job.get('silhouetteGuard',False)
    if protect_shape and not stable:
        import hlod_silhouette
        base.update(builder.read_bytes())
        base.update(Path(hlod_silhouette.__file__).read_bytes())
        legacy=prior=None
    if job.get('spatialRefinement') and not stable:
        base.update(Path(__file__).with_name('hlod_refine.py').read_bytes())
    code = ('build_proxy.py','uv_worker.py','hlod_topology.py','hlod_mesh_io.py','hlod_reduction.py','hlod_channels.py')
    pipeline = hashlib.sha256(b''.join(Path(__file__).with_name(name).read_bytes() for name in code)).hexdigest()
    if stable:
        for path in hlod_mesh_io.input_files(job,folder):
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for data in iter(lambda:stream.read(1<<20),b''):digest.update(data)
            base.update(path.relative_to(folder).as_posix().encode('utf-8'))
            base.update(digest.digest())
    if full and job.get('topologyPolicy') and not stable:
        base.update((legacy_pipeline or pipeline).encode('ascii'))
    fingerprint = base.hexdigest()
    if stable:legacy=prior=None
    compatible = {fingerprint}
    if prior: compatible.add(prior.hexdigest())
    return fingerprint, compatible, legacy, pipeline, legacy_pipeline
