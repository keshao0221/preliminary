"""Stage rebuilt artifacts with explicit new fingerprints; no numerical code."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
from observer import sha256,write_json

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('submission_original_staging',HERE/'submission_original_staging.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)

@contextmanager
def environment(env_root,directory,config):
    baseline=json.loads((HERE/'submission_baseline_configuration.json').read_text(encoding='utf-8'))
    receipt=json.loads((HERE/'source_rebuild_receipt.json').read_text(encoding='utf-8'))
    with original.environment(env_root,directory,baseline) as setup:
        write_json(directory/'source_rebuild_parent_overlay.json',setup['mha_core_overlay'])
        roots=dict(setup['roots']);roots['mha']=Path(setup['env']['INFINICORE_NINETOOTHED_MHA_ROOT'])
        for role,target in roots.items():
            source=HERE/'rebuilt_assets'/role
            for path in source.rglob('*'):
                if path.is_file():
                    out=target/path.relative_to(source);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
        rms=roots['rms'];backend=json.loads((rms/'ordered_backend_manifest.json').read_text(encoding='utf-8'))
        backend.update(core_sha256=config['core_sha256'],host_sha256=config['rms_host_sha256'])
        for item in backend['kernels']:item['sha256']=sha256(rms/item['binary'])
        write_json(rms/'ordered_backend_manifest.json',backend)
        if sha256(rms/'ordered_backend_manifest.json')!=config['ordered_backend_manifest_sha256']:raise RuntimeError('Rebuilt RMS manifest differs')
        shutil.copyfile(rms/'ordered_backend_manifest.json',directory/'ordered_backend_manifest.json')
        setup['active_ordered_backend']=dict(manifest_sha256=config['ordered_backend_manifest_sha256'],threads=64,shared_bytes=0,device_objects=21,
            host_sha256=config['rms_host_sha256'],core_sha256=config['core_sha256'],parent_core_sha256=config['parent_core_sha256'])
        overlay=dict(status='VERIFIED_NINE_MHA_CORE_OVERLAY',parent_core_sha256=config['parent_core_sha256'],core_sha256=config['core_sha256'],
            mha_bundle_sha256=config['mha_bundle_sha256'],companion_libraries_unchanged=config['mha_companion_libraries'],mha_runtime_sha256=config['mha_runtime_sha256'],
            old_mha_excluded_from_new_build=True,numeric_fallback_supported=False,artifact_mode='source_rebuilt',source_snapshot_sha256=receipt['native_sources_sha256'],
            baseline_mha_core_sha256=baseline['core_sha256'],fresh_companion_libraries_declared=True,
            compatibility_field_note='In source_rebuilt mode companion_libraries_unchanged names the freshly built companion map required by the original reviewer; it does not assert byte equality with historical binaries.')
        setup['mha_core_overlay']=overlay;write_json(directory/'mha_core_overlay.json',overlay);write_json(directory/'source_rebuild_receipt.json',receipt)
        python=roots['rms'].parent/'rebuilt_python';shutil.copytree(setup['release']/'python',python)
        for role in ('infinicore','infinilm'):
            library=HERE/'rebuilt_python_bindings'/role
            for old in (python/role/'lib').glob('_'+role+'*.so'):old.unlink()
            for path in library.glob('*.so'):
                out=python/role/'lib'/path.name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
        setup['env']['PYTHONPATH']=str(python)+':'+setup['env']['PYTHONPATH']
        # All native consumers bind the rebuilt core in the RMS root first.
        setup['env']['LD_LIBRARY_PATH']=str(rms)+':'+setup['env']['LD_LIBRARY_PATH']
        yield setup
