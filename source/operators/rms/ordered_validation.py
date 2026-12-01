"""Verify active ordered host geometry and actual device-object fingerprints."""
import hashlib
import json

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def validate(root):
    path=root/'ordered_backend_manifest.json';raw=path.read_bytes();manifest=json.loads(raw)
    if manifest['threads']!=64 or manifest['shared_bytes']!=0 or len(manifest['kernels'])!=21: raise RuntimeError('Ordered launch geometry differs')
    if digest(root/'libminimax_nine_rms_norm_runtime.so')!=manifest['host_sha256'] or digest(root/'libinfinicore_cpp_api.so')!=manifest['core_sha256']: raise RuntimeError('Ordered active host/core fingerprint differs')
    expected={(tile,pair) for tile in (128,1024,8192) for pair in ('f32_f32','f16_f16','f16_bf16','f16_f32','bf16_bf16','bf16_f16','bf16_f32')}
    if {(k['tile'],k['pair']) for k in manifest['kernels']}!=expected: raise RuntimeError('Ordered dtype/tile matrix differs')
    for item in manifest['kernels']:
        if item['block']!=[64,1,1] or item['shared_bytes']!=0 or digest(root/item['binary'])!=item['sha256']: raise RuntimeError('Ordered device-object/launch fingerprint differs')
    return dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),threads=64,shared_bytes=0,device_objects=21,host_sha256=manifest['host_sha256'],core_sha256=manifest['core_sha256'])
