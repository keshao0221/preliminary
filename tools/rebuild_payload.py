"""Bind newly compiled artifacts to unchanged CPU/GPU numerical contracts."""
import copy
import hashlib
import json
from pathlib import Path

def sha(raw):return hashlib.sha256(raw).hexdigest()

def overlay(root,work,manifest,files):
    work=Path(work).resolve();report=json.loads((work/'build_report.json').read_text(encoding='utf-8'));expected=json.loads((root/'config/build_inputs.json').read_text(encoding='utf-8'))
    if report['status']!='OFFLINE_SOURCE_BUILD_COMPLETED' or not report['native_complete'] or not report['operators_complete'] or report['source_snapshot_sha256']!=expected['native_sources_sha256']:
        raise RuntimeError('A complete build from this source snapshot is required')
    for item in report['libraries']+report['kernels']:
        if sha((work/item['path']).read_bytes())!=item['sha256']:raise RuntimeError('Rebuilt artifact modified: '+item['path'])
    baseline=copy.deepcopy(manifest['configuration']);config=copy.deepcopy(baseline);assets=work/'rebuilt_assets'
    for path in assets.rglob('*'):
        if path.is_file() and (path.suffix in ('.so','.hsaco') or path.name in ('generation_report.json','compiler_metadata.json','ninetoothed_generated.py')):
            files['rebuilt_assets/'+path.relative_to(assets).as_posix()]=path.read_bytes()
    files['submission_original_staging.py']=files['staging.py'];files['staging.py']=(root/'tools/rebuilt_staging.py').read_bytes()
    files['submission_baseline_configuration.json']=(json.dumps(baseline,indent=2)+'\n').encode()
    for role in ('cast','rotary','mrope','silu','swiglu','rms'):
        stem='rms_norm' if role=='rms' else role
        config[role+'_host_sha256']=sha((assets/role/('libminimax_nine_'+stem+'_runtime.so')).read_bytes())
    config['core_sha256']=sha((assets/'rms/libinfinicore_cpp_api.so').read_bytes())
    config['mha_runtime_sha256']=sha((assets/'mha/libminimax_nine_mha_runtime.so').read_bytes())
    config['mha_companion_libraries']={name:sha((assets/'rms'/name).read_bytes()) for name in ('libinfiniop.so','libinfinirt.so','libinfiniccl.so')}
    for item in config['mha_kernel_manifest']['kernels']:
        path=assets/'mha'/item['binary'];item['sha256']=sha(path.read_bytes())
        generation=json.loads((assets/'mha'/('tile'+str(item['head_tile']))/'generation_report.json').read_text(encoding='utf-8'))
        actual=next(k for k in generation['kernels'] if k['dtype']==item['dtype'])
        if item['shared_bytes']!=actual['shared_bytes']:raise RuntimeError('Rebuilt MHA LDS differs from compiled native header')
    # Old ordered-backend semantics are unchanged; bind the new object identities.
    from zipfile import ZipFile
    deps=json.loads((root/'config/runtime_dependencies.json').read_text(encoding='utf-8'))
    ordered=next(v for v in deps if v['role']=='parent_ordered')
    with ZipFile(root/ordered['package_path']) as z:backend=json.loads(z.read('ordered_backend_manifest.json'))
    backend.update(core_sha256=config['core_sha256'],host_sha256=config['rms_host_sha256'])
    for item in backend['kernels']:item['sha256']=sha((assets/'rms'/item['binary']).read_bytes())
    config['ordered_backend_manifest_sha256']=sha((json.dumps(backend,indent=2)+'\n').encode())
    # Rebuild both Python native bindings, while retaining frozen Python/model code.
    bindings={}
    for role in ('infinicore','infinilm'):
        project='InfiniCore' if role=='infinicore' else 'InfiniLM'
        candidates=sorted((work/'src'/project/'build/linux/x86_64/release').glob('_'+role+'*.so'))
        if len(candidates)!=1:raise RuntimeError('Missing/ambiguous rebuilt '+role+' extension')
        path=candidates[0];files['rebuilt_python_bindings/'+role+'/'+path.name]=path.read_bytes();bindings[role]=dict(name=path.name,sha256=sha(path.read_bytes()))
    receipt=dict(mode='source_rebuilt',native_sources_sha256=expected['native_sources_sha256'],build_report_sha256=sha((work/'build_report.json').read_bytes()),
        rebuilt_core_sha256=config['core_sha256'],python_bindings=bindings,original_verified_core_sha256=baseline['core_sha256'],
        numeric_contracts_changed=False,source_staging_and_asset_fingerprints_rebound=True,rebuilt_objects_gpu_verification_pending=True)
    files['source_rebuild_receipt.json']=(json.dumps(receipt,indent=2)+'\n').encode()
    manifest=copy.deepcopy(manifest);manifest['configuration']=config;manifest['source_rebuild']=receipt
    manifest['files']=[dict(path=name,bytes=len(raw),sha256=sha(raw)) for name,raw in sorted(files.items()) if name!='integration_manifest.json']
    return manifest,files,receipt
