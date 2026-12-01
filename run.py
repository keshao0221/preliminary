"""8-card MiniMax-H3 final FL2VA run (768x928, 50 steps, 124 frames, seed 42)."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import stat
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import traceback
import uuid
import zipfile


ENTRY_MARKER = "H3_FINAL_FL2VA_ENTRY_V2"
BUNDLE_NAME = "minimax_h3_resident_adaln_ab_v56_project.zip"
BUNDLE_SHA = "07813acfa6be874953a124f89c8322df561c2188cf8e0b64537baae7519017e3"
ENV_BUNDLE_NAME = "minimax_h3_portable_v1.zip"
ENV_BUNDLE_SHA = "c5aa13d94a918a348be9df9154acdd2ad250656156c0d4f2289c519363577946"
WHEEL_HELPER_SHA = "985543381f7e059f3bc70463c62d376d0948ed09ba1ed48d6aef05b09ce79331"
IMAGE_SHA = "1e71abf29876f248088a11211a350ed3d26a0c68aa34f6e45738771eb2d45a22"
FRAME_ARCHIVE_SHA = "aa6cc58efe472bc1a3e9fd2ec12a78a8abb003facb392b777e2f85be37c23685"
MODEL_PATH = "/public/home/aclsylqidf/shared/MiniMax-H3"
SUCCESS = "FINAL_FL2VA_OUTPUT_VERIFIED"
FINAL_PROFILE = "fl2va_768x928_124f_50steps"
FINAL_GENERATION = dict(width=768, height=928, num_frames=124, steps=50, fps=24)
EXPECTED_H3 = FINAL_GENERATION["steps"] - 1
EXPECTED_MHA = EXPECTED_H3 * 52 * 8
ARM_SUCCESS = "RESIDENT_V56_ADALN_ARM_COMPLETED"
POLICIES = ("baseline", "fused")
WORKER_DEADLINE = 1720
MODEL_TIMEOUT = 1430
INPUTS_VERIFIED = "UPLOADED_ZIPS_VERIFIED"

TP8_CCL_PROBE = """
def _read_prefix(path, limit=4096):
    try:
        with open(path, "rb") as stream:
            raw = stream.read(limit)
        return dict(readable=True, bytes=len(raw), text=raw.decode("utf-8", "replace").strip()[:400])
    except OSError as error:
        return dict(readable=False, error=type(error).__name__, detail=str(error)[:200])


def _list_directory(path, limit=64):
    try:
        names = sorted(os.listdir(path))
    except OSError as error:
        return dict(readable=False, error=type(error).__name__)
    return dict(readable=True, count=len(names), sample=names[:limit])


def _dtk_libraries():
    import glob
    rows = []
    patterns = ("/opt/dtk-26.04/lib/librccl.so*", "/opt/dtk-26.04/rccl/lib/librccl.so*",
                "/opt/dtk-26.04/lib/libamdhip64.so*", "/opt/dtk-26.04/lib/libhsa-runtime64.so*")
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            try:
                info = os.stat(path)
            except OSError:
                continue
            rows.append(dict(path=path, bytes=info.st_size, modified_unix=int(info.st_mtime)))
    return rows


def communicator_environment():
    keys = ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT", "PYTHONPATH", "PATH", "ROCM_PATH",
            "HIP_PATH", "DTKROOT", "HYHAL_PATH", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE",
            "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE", "NCCL_SHM_DISABLE", "NCCL_DMABUF_ENABLE",
            "NCCL_TOPO_FILE", "NCCL_NET_PLUGIN", "NCCL_IGNORE_CPU_AFFINITY",
            "HSA_ENABLE_SDMA", "HSA_FORCE_FINE_GRAIN_PCIE", "HSA_NO_SCRATCH_RECLAIM",
            "MIOPEN_FIND_MODE", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    return {key: os.environ.get(key) for key in keys}


def communicator_system_snapshot():
    return dict(proc_version=_read_prefix("/proc/version"),
                numa_balancing=_read_prefix("/proc/sys/kernel/numa_balancing"),
                pci_devices=_list_directory("/sys/bus/pci/devices"),
                drm=_list_directory("/sys/class/drm"),
                kfd=_list_directory("/sys/class/kfd"),
                cpu0_topology=_list_directory("/sys/devices/system/cpu/cpu0/topology"),
                dtk_libraries=_dtk_libraries())


def nccl_version(path):
    import ctypes
    try:
        library = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        encoded = ctypes.c_int(0)
        function = library.ncclGetVersion
        function.argtypes = [ctypes.POINTER(ctypes.c_int)]
        function.restype = ctypes.c_int
        status = function(ctypes.byref(encoded))
        value = encoded.value
        return dict(status=status, encoded=value,
                    text="%d.%d.%d" % (value // 10000, value // 100 % 100, value % 100))
    except Exception as error:
        return dict(error=repr(error)[:300])


def probe_tp8_ccl(report_path, devices=None):
    devices = list(range(8)) if devices is None else list(devices)
    report = dict(status="STARTING", scope="local communicator initialization", devices=devices,
                  weights_loaded=False, model_executed=False, collectives_executed=False,
                  started_utc=datetime.now(timezone.utc).isoformat())
    write_json(report_path, report)
    try:
        import ctypes
        import infinicore
        import torch
        from infinicore.lib import _infinicore
        from infinilm.distributed import DistConfig
        from infinilm.lib import _infinilm
        from cast_observer_base import all_loaded_library_paths, loaded_library_paths

        report.update(environment=communicator_environment(),
                      system=communicator_system_snapshot(),
                      python=sys.version,
                      torch=dict(version=str(torch.__version__), hip=torch.version.hip,
                                 file=str(Path(torch.__file__).resolve()),
                                 visible_devices=torch.cuda.device_count()))
        scheduled = list(DistConfig(tp_device_ids=devices).tp_device_ids)
        if scheduled != devices:
            raise RuntimeError("Scheduled TP device list differs from the request")
        if torch.cuda.device_count() <= max(devices):
            raise RuntimeError("Requested devices are not visible to the probe")
        device = infinicore.device("cuda", devices[0])
        native_type = device._underlying.type
        if native_type != _infinicore.Device.Type.HYGON:
            raise RuntimeError("Communicator probe requires the HYGON device type")
        infinicore.set_device(device)
        selected = loaded_library_paths("libinfiniccl.so", "librccl.so", "libnccl.so",
                                        "libhsa-runtime64.so", "libamdhip64.so", "librocblas.so",
                                        "libhipblas.so", "libtorch_hip.so", "libc10_hip.so")
        candidates = [p for p in selected if Path(p).name.startswith("libinfiniccl.so")]
        rccl = [p for p in selected if Path(p).name.startswith("librccl.so")]
        extension = Path(_infinilm.__file__).resolve(strict=True)
        report.update(native_device_type=int(native_type), mapped_libraries=all_loaded_library_paths(),
                      selected_libraries=selected,
                      infinilm_extension=dict(path=str(extension), sha256=sha256(extension)))
        report["rccl_version"] = nccl_version(rccl[0]) if len(rccl) == 1 else dict(error="ambiguous librccl identity")
        if len(candidates) != 1:
            raise RuntimeError("Cannot identify one already-loaded InfiniCCL object")
        ccl_path = candidates[0]
        ccl_sha = sha256(ccl_path)
        report["infiniccl"] = dict(path=ccl_path, sha256=ccl_sha)
        if ccl_sha != "81183241721bbacca06afa8a269ec3c2bbe80a09f74527a6690d53d4a35d2bf3":
            raise RuntimeError("The mapped InfiniCCL object differs from the pinned runtime")
        write_json(report_path, report)
        library = ctypes.CDLL(ccl_path, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        init = library.infinicclCommInitAll
        init.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                         ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        init.restype = ctypes.c_int
        destroy = library.infinicclCommDestroy
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = ctypes.c_int
        ids = (ctypes.c_int * len(devices))(*devices)
        communicators = (ctypes.c_void_p * len(devices))()
        report["status"] = "COMM_INIT_BEGIN"
        write_json(report_path, report)
        print("H3_PUBLIC_PHASE tp8_ccl COMM_INIT_BEGIN", len(devices), flush=True)
        started = time.monotonic()
        status = init(int(native_type), communicators, len(devices), ids)
        report.update(status="COMM_INIT_RETURNED", native_status=status,
                      init_wall_seconds=time.monotonic() - started,
                      nonnull_handles=sum(bool(handle) for handle in communicators))
        write_json(report_path, report)
        print("H3_PUBLIC_PHASE tp8_ccl COMM_INIT_RETURNED", status, flush=True)
        if status != 0 or not all(communicators) or len(set(communicators)) != len(devices):
            raise RuntimeError("InfiniCCL did not initialize unique communicators")
        report["destroy_statuses"] = [destroy(handle) for handle in communicators]
        if any(report["destroy_statuses"]):
            raise RuntimeError("InfiniCCL communicator destruction reported an error")
        report["status"] = "COMM_INIT_AND_DESTROY_PASSED"
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
    write_json(report_path, report)
    return 0 if report["status"] == "COMM_INIT_AND_DESTROY_PASSED" else 2


"""



LOADED_LIBRARY_OBSERVATION = """
class _DlPhdrInfoPrefix(ctypes.Structure):
    # The initial ElfW(Addr) and char* fields of glibc's dl_phdr_info.
    _fields_ = [("load_address", ctypes.c_size_t), ("name", ctypes.c_char_p)]


def _dl_phdr_names():
    try:
        iterate = ctypes.PyDLL(None).dl_iterate_phdr
    except AttributeError as error:
        raise RuntimeError("The process loader cannot enumerate its shared objects") from error
    # The callback runs Python code while glibc holds the loader lock.
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(_DlPhdrInfoPrefix), ctypes.c_size_t, ctypes.c_void_p
    )
    iterate.argtypes = [callback_type, ctypes.c_void_p]
    iterate.restype = ctypes.c_int
    prefix_size = ctypes.sizeof(_DlPhdrInfoPrefix)
    names = []

    @callback_type
    def collect(info, size, _data):
        if not info or size < prefix_size:
            return 1
        name = info.contents.name
        if name:
            names.append(name)
        return 0

    if iterate(collect, None) != 0 or not names:
        raise RuntimeError("The process loader returned an incomplete shared-object inventory")
    return names


def all_loaded_library_paths():
    paths = set()
    for raw in _dl_phdr_names():
        path = Path(os.fsdecode(raw))
        if not path.is_absolute():
            continue
        try:
            paths.add(str(path.resolve(strict=True)))
        except OSError:
            continue
    return sorted(paths)


def loaded_library_paths(*name_fragments):
    paths = set()
    for raw in _dl_phdr_names():
        path = Path(os.fsdecode(raw))
        if not any(fragment in path.name for fragment in name_fragments):
            continue
        if not path.is_absolute():
            raise RuntimeError("The loader returned a non-absolute library path: " + str(path))
        paths.add(str(path.resolve(strict=True)))
    return sorted(paths)


def mapped_core_paths():
    return loaded_library_paths("libinfinicore_cpp_api.so")
"""

OFFLINE_HTTPCORE_SETUP = """
def configure_offline_httpcore(runtime, directory):
    # Preserve httpcore's own optional-dependency fallback in the offline child.
    imports = (
        ("httpcore/_sync/__init__.py", "HTTP2Connection",
         "2410c8817b7995ad4b089d6c2d078a863285a4b9e936bf12beceb3da78b77e08"),
        ("httpcore/_async/__init__.py", "AsyncHTTP2Connection",
         "116765dafe2d867007cc9a6a8d4e21d9af03522180bcd896ae48a2f697e14dfd"),
    )
    changes = []
    for name, symbol, expected_sha in imports:
        path = runtime["site"] / name
        raw = path.read_bytes()
        before_sha = hashlib.sha256(raw).hexdigest()
        if before_sha != expected_sha:
            raise RuntimeError("Unexpected httpcore wheel source: " + name)
        code = raw.decode("utf-8")
        original = (
            f"try:\\n    from .http2 import {symbol}\\n"
            "except ImportError:  # pragma: nocover"
        )
        guarded = (
            "try:\\n    if _os.environ.get('HF_HUB_OFFLINE') == '1':\\n"
            "        raise ImportError('HTTP/2 is disabled for the offline runtime')\\n"
            f"    from .http2 import {symbol}\\n"
            "except ImportError:  # pragma: nocover"
        )
        if code.count(original) != 1:
            raise RuntimeError("Unexpected optional HTTP/2 import layout: " + name)
        updated = ("import os as _os\\n\\n" + code.replace(original, guarded)).encode("utf-8")
        path.write_bytes(updated)
        changes.append(dict(path=name, before_sha256=before_sha,
                            after_sha256=hashlib.sha256(updated).hexdigest()))
    write_json(directory / "offline_http2.json",
               dict(mode="HTTPCORE_OPTIONAL_IMPORT_FALLBACK", httpcore_version="1.0.9",
                    offline=runtime["env"].get("HF_HUB_OFFLINE"), source_changes=changes))
    print("H3_PUBLIC_OFFLINE_HTTP2_FALLBACK_READY", flush=True)
"""

LAZY_ACCELERATE_TRACKERS_SETUP = """
def configure_lazy_accelerate_trackers(runtime, directory):
    # The FL2VA path does not request training trackers. Keep discovery
    # available for callers that explicitly ask Accelerate for a tracker.
    name = "accelerate/tracking.py"
    path = runtime["site"] / name
    raw = path.read_bytes()
    before_sha = hashlib.sha256(raw).hexdigest()
    if before_sha != "0b88474247d78f013bc2e3421ad336965d118bd36a5db61d5eaaa25bf931999a":
        raise RuntimeError("Unexpected Accelerate tracking source: " + name)
    source = raw.decode("utf-8")
    start = source.index("_available_trackers = []\\n")
    end = source.index("logger = get_logger(__name__)\\n", start)
    scan = source[start:end].rstrip()
    getter = (
        'def get_available_trackers():\\n'
        '    "Returns a list of all supported available trackers in the system"\\n'
        '    return _available_trackers\\n'
    )
    lazy_getter = (
        "@lru_cache(maxsize=1)\\n"
        "def get_available_trackers():\\n"
        '    "Discover available trackers when requested."\\n'
        + indent(scan, "    ") + "\\n"
        "    return _available_trackers\\n"
    )
    without_scan = source[:start] + source[end:]
    if without_scan.count(getter) != 1 or without_scan.count("from functools import wraps\\n") != 1:
        raise RuntimeError("Unexpected Accelerate tracker discovery layout")
    updated = without_scan.replace("from functools import wraps\\n", "from functools import lru_cache, wraps\\n", 1)
    updated = updated.replace(getter, lazy_getter, 1).encode("utf-8")
    path.write_bytes(updated)
    write_json(directory / "accelerate_tracker_setup.json",
               dict(mode="LAZY_TRACKER_DISCOVERY", accelerate_version="1.14.0", path=name,
                    before_sha256=before_sha, after_sha256=hashlib.sha256(updated).hexdigest()))
    print("H3_PUBLIC_LAZY_TRACKER_DISCOVERY_READY", flush=True)
"""

OPTIONAL_DIFFUSERS_METADATA_SETUP = """
def configure_optional_diffusers_metadata(runtime, directory):
    name = "diffusers/utils/import_utils.py"
    path = runtime["site"] / name
    raw = path.read_bytes()
    before_sha = hashlib.sha256(raw).hexdigest()
    if before_sha != "37a817bcfcd979a333d6bbb5cda3272ca42d9d9548cfc47aba9fe73cb3f840b9":
        raise RuntimeError("Unexpected Diffusers dependency probe source: " + name)
    source = raw.decode("utf-8")
    # These detection-only features are outside the selected FL2VA path.
    # Preserve the original metadata check for the required runtime and PEFT.
    optional_generic = (
        "aiter", "auto_round", "better_profanity", "bitsandbytes", "compel", "cosmos_guardrail",
        "flash_attn", "flash_attn_3", "flashpack", "ftfy", "gguf", "imageio", "inflect",
        "kernels", "kornia", "librosa", "matplotlib", "modelopt", "nltk", "note_seq", "optimum",
        "outlines", "pytorch_retinaface", "sageattention", "scipy", "sdnq", "sentencepiece",
        "tensorboard", "timm", "torch_mlu", "torch_neuronx", "torch_npu", "torch_xla", "torchao",
        "torchsde", "unidecode", "wandb", "xformers",
    )
    # These dedicated optional checks already handle PackageNotFoundError.
    probes = (
        ("importlib_metadata.version(pkg)", "_optional_distribution_version(pkg)", 2),
        ('importlib_metadata.version("beautifulsoup4")', '_optional_distribution_version("beautifulsoup4")', 1),
        ('importlib_metadata.version("invisible-watermark")', '_optional_distribution_version("invisible-watermark")', 1),
        (
            "    global _package_map\\n",
            "    global _package_map\\n"
            "    version_for = (_optional_distribution_version if pkg_name in _FL2VA_OPTIONAL_PROBES\\n"
            "                   else importlib_metadata.version)\\n",
            1,
        ),
        ("pkg_version = importlib_metadata.version(pkg_name)", "pkg_version = version_for(pkg_name)", 1),
    )
    for original, replacement, count in probes:
        if source.count(original) != count:
            raise RuntimeError("Unexpected optional Diffusers dependency probe: " + original)
        source = source.replace(original, replacement)
    anchor = "def _is_package_available("
    if source.count(anchor) != 1:
        raise RuntimeError("Unexpected Diffusers availability helper layout")
    helper = (
        f"_FL2VA_OPTIONAL_PROBES = {optional_generic!r}\\n\\n\\n"
        "def _optional_distribution_version(distribution):\\n"
        "    try:\\n"
        "        return importlib_metadata.version(distribution)\\n"
        "    except (FileNotFoundError, PermissionError) as error:\\n"
        "        logger.warning('Optional Diffusers package %s metadata unavailable (%s)',\\n"
        "                       distribution, type(error).__name__)\\n"
        "        raise importlib_metadata.PackageNotFoundError(distribution) from error\\n\\n\\n"
    )
    updated = source.replace(anchor, helper + anchor, 1).encode("utf-8")
    path.write_bytes(updated)
    write_json(directory / "diffusers_optional_metadata.json",
               dict(mode="FL2VA_OPTIONAL_METADATA_NOT_AVAILABLE", diffusers_version="0.40.0.dev0", path=name,
                    optional_probes=["ONNX variants", "OpenCV variants", "beautifulsoup4", "invisible-watermark"],
                    optional_generic_probes=optional_generic,
                    before_sha256=before_sha, after_sha256=hashlib.sha256(updated).hexdigest()))
    print("H3_PUBLIC_OPTIONAL_DIFFUSERS_METADATA_READY", flush=True)
"""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def record_entry(directory):
    source = Path(__file__).resolve().read_bytes()
    (directory / "entry_runtime_source.py").write_bytes(source)
    return sha(source)


def unpack_release(bundle, destination):
    with bundle.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != BUNDLE_SHA:
            raise RuntimeError("Upload the ZIP paired with this entry: " + BUNDLE_NAME)
        manifest = json.loads(archive.read("release_manifest.json"))
        rows = manifest["files"]
        names = archive.namelist()
        if (len(set(names)) != len(names) or len(rows) + 1 != len(names)
                or {r["path"] for r in rows} | {"release_manifest.json"} != set(names)
                or sum(item.file_size for item in archive.infolist()) > 100 * 1024**2):
            raise RuntimeError("Resident release membership or size differs")
        for row in rows:
            name = row["path"]
            part = PurePosixPath(name)
            if (part.is_absolute() or ".." in part.parts or ":" in name or "\\" in name
                    or stat.S_ISLNK(archive.getinfo(name).external_attr >> 16)):
                raise RuntimeError("Unsafe release member: " + name)
            target = destination.joinpath(*part.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if archive.getinfo(name).file_size != row["bytes"]:
                raise RuntimeError("Release member size differs: " + name)
            with archive.open(name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024**2)
            if file_sha(target) != row["sha256"]:
                raise RuntimeError("Release member SHA differs: " + name)
    return manifest


def public_frame(env_root, directory, explicit_path):
    jpeg = explicit_path or env_root / "input/Golde33443.jpg"
    if explicit_path is None and not jpeg.is_file():
        jpeg = env_root / "Golde33443.jpg"
    if explicit_path is not None or jpeg.is_file():
        raw = jpeg.read_bytes()
        provenance = dict(source="EXACT_PUBLIC_JPEG", source_path=str(jpeg))
    else:
        source = env_root / "minimax_h3_mha_same_input_v4.zip"
        if file_sha(source) != FRAME_ARCHIVE_SHA:
            raise RuntimeError("Existing public image archive differs: " + str(source))
        with zipfile.ZipFile(source) as archive:
            info = archive.getinfo("first_frame.jpg")
            if archive.namelist().count(info.filename) != 1 or info.file_size != 212652:
                raise RuntimeError("Public JPEG archive inventory differs")
            raw = archive.read(info)
        provenance = dict(source="EXACT_PUBLIC_JPEG_MEMBER_IN_EXISTING_AFS_ARCHIVE", source_path=str(source),
                          source_sha256=FRAME_ARCHIVE_SHA, source_member="first_frame.jpg")
    if len(raw) != 212652 or sha(raw) != IMAGE_SHA:
        raise RuntimeError("Specified public JPEG bytes differ")
    path = directory / "first_frame.jpg"
    path.write_bytes(raw)
    save(directory / "public_frame_provenance.json", dict(provenance, image_bytes=len(raw), image_sha256=IMAGE_SHA))
    return path


def input_locations(env_root, explicit):
    candidates = ([explicit.resolve()] if explicit else []) + [
        env_root / "input", env_root, Path(__file__).resolve().parent, Path.cwd()
    ]
    below_root = []
    errors = []
    for folder, children, _ in os.walk(env_root, onerror=lambda error: errors.append(str(error))):
        path = Path(folder)
        depth = len(path.relative_to(env_root).parts)
        if depth:
            below_root.append(path)
        children[:] = sorted(name for name in children if depth < 2 and not name.startswith(".")
                             and not name.endswith("_runs") and name != "portable_releases")
        if len(below_root) >= 200:
            break
    return list(dict.fromkeys(candidates + below_root)), errors


def find_upload(locations, name, expected_bytes, expected_sha, split_cache=None):
    attempts = []
    for root in locations:
        path = root / name
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != expected_bytes:
                attempts.append(dict(path=str(path), status="WRONG_TYPE_OR_SIZE", bytes=info.st_size))
            elif file_sha(path) == expected_sha:
                return dict(status="SHA256_VERIFIED", path=str(path), sha256=expected_sha, rejected=attempts)
            else:
                attempts.append(dict(path=str(path), status="WRONG_SHA256"))
        except FileNotFoundError:
            pass
        except OSError as error:
            attempts.append(dict(path=str(path), status="READ_ERROR", error=repr(error)))
        parts = sorted(root.glob(name + ".part[0-9][0-9][0-9]"))
        if parts:
            total = sum(part.stat().st_size for part in parts)
            if total != expected_bytes:
                attempts.append(dict(path=str(root), status="SPLIT_WRONG_SIZE", parts=len(parts), bytes=total))
                continue
            if split_cache is None:
                attempts.append(dict(path=str(root), status="SPLIT_CACHE_NOT_CONFIGURED", parts=len(parts)))
                continue
            split_cache.mkdir(parents=True, exist_ok=True)
            joined = split_cache / name
            if not joined.is_file() or joined.stat().st_size != expected_bytes or file_sha(joined) != expected_sha:
                with joined.open("wb") as output:
                    for part in parts:
                        with part.open("rb") as source:
                            shutil.copyfileobj(source, output, length=1024**2)
            if joined.stat().st_size == expected_bytes and file_sha(joined) == expected_sha:
                return dict(status="SPLIT_REASSEMBLED_SHA256_VERIFIED", path=str(joined),
                            sha256=expected_sha, parts=len(parts), rejected=attempts)
            attempts.append(dict(path=str(joined), status="SPLIT_REASSEMBLED_WRONG_SHA256"))
    return dict(status="NO_MATCHING_READABLE_UPLOAD", rejected=attempts)


def locate_inputs(env_root, directory, explicit):
    locations, errors = input_locations(env_root, explicit)
    split_cache = env_root / "split_inputs"
    project = find_upload(locations, BUNDLE_NAME, 69807466, BUNDLE_SHA, split_cache)
    portable = find_upload(locations, ENV_BUNDLE_NAME, 110893566, ENV_BUNDLE_SHA, split_cache)
    summary = dict(afs_root=str(env_root), checked_directory_count=len(locations), project=project, environment=portable)
    save(directory / "uploaded_inputs.json", dict(summary, checked_directories=list(map(str, locations)), scan_errors=errors))
    print("H3_RESIDENT_V56_UPLOADS", json.dumps(summary, separators=(",", ":")), flush=True)
    return project.get("path"), portable.get("path")


def amend_source(payload, name, changes, original=None):
    target = payload / name
    raw = target.read_bytes() if original is None else original
    code = raw.decode("utf-8")
    for before, after in changes:
        if code.count(before) != 1:
            raise RuntimeError("Unexpected authenticated source layout: " + name)
        code = code.replace(before, after)
    updated = code.encode("utf-8")
    target.write_bytes(updated)
    return dict(path=name, before_sha256=sha(raw), after_sha256=sha(updated))


def prepare_portable_io(payload, portable):
    # Apply host I/O and the bounded A/B launch after validating the project.
    with zipfile.ZipFile(payload / "parent/runtime/runtime_template.zip") as template:
        original_launcher = template.read("v5_reference.py")
        original_core_observer = template.read("cast_observer_base.py")
        original_blas_runtime = template.read("rocblas_runtime.py")
        original_cpu_check = template.read("cpu_check.py")
    with zipfile.ZipFile(portable) as archive:
        original_wheels = archive.read("wheel_runtime.py")
    if sha(original_wheels) != WHEEL_HELPER_SHA:
        raise RuntimeError("Portable wheel helper SHA differs")

    materialize = amend_source(payload, "development/multicase/materialize.py", [
        ("import json\n", "import json\nimport os\n"),
        ("'review_remote.py', 'supervisor.py'}", "'review_remote.py', 'supervisor.py', 'v5_reference.py'}"),
        ("        source = (package / item['package_path']).resolve()", """        if item['role'] == 'portable':
            uploaded = Path(os.environ['MINIMAX_RESIDENT_PORTABLE_ZIP'])
            if uploaded.stat().st_size != item['bytes'] or sha_file(uploaded) != item['sha256']:
                raise ValueError('Uploaded portable archive differs')
            continue
        source = (package / item['package_path']).resolve()"""),
    ])
    promotion = amend_source(payload, "development/multicase/tile64_materialize.py", [
        ("'platform_runtime.py','tile64_overlay.py'",
         "'platform_runtime.py','portable_wheel_stream.py','cast_observer_base.py','rocblas_runtime.py',"
         "'cpu_check.py','tile64_overlay.py'"),
    ])
    install = amend_source(payload, "development/runtime/v5_reference.py", [
        ("            destination = release.joinpath(*path.parts)", """            if item["path"] == "python_wheels.zip":
                with archive.open(entry) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                        raise RuntimeError("Embedded wheel archive SHA differs")
                continue
            destination = release.joinpath(*path.parts)"""),
    ], original_launcher)
    wheels = amend_source(payload, "development/runtime/portable_wheel_stream.py", [
        ("    archive_path = Path(archive_path).resolve(strict=True)\n"
         '    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or sha256_file(archive_path) != expected_sha256:',
         """    in_memory = isinstance(archive_path, io.BytesIO)
    if in_memory:
        archive_path.seek(0)
        actual_sha256 = hashlib.file_digest(archive_path, "sha256").hexdigest()
        archive_path.seek(0)
    else:
        archive_path = Path(archive_path).resolve(strict=True)
        actual_sha256 = sha256_file(archive_path)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or actual_sha256 != expected_sha256:"""),
        ("        environment = dict(os.environ)", "        if in_memory:\n            archive_path.close()\n        environment = dict(os.environ)"),
    ], original_wheels)
    staging = amend_source(payload, "development/runtime/staging_parent.py", [
        ("import os\n", "import os\nimport hashlib\nimport io\nfrom textwrap import indent\nimport zipfile\n"),
        ("@contextmanager\ndef environment(env_root,directory,config):",
         OFFLINE_HTTPCORE_SETUP + LAZY_ACCELERATE_TRACKERS_SETUP + OPTIONAL_DIFFUSERS_METADATA_SETUP
         + "\n\n@contextmanager\ndef environment(env_root,directory,config):"),
        ("    release,_=v5.install(env_root/config['portable_bundle_name'],env_root/'portable_releases')\n"
         "    helper=v5.load_helper(release)",
         """    portable = Path(os.environ['MINIMAX_RESIDENT_PORTABLE_ZIP'])
    release, _ = v5.install(portable, env_root / 'portable_releases_streamed')
    helper = load('public_portable_wheel_stream', HERE / 'portable_wheel_stream.py')"""),
        ("    with tempfile.TemporaryDirectory(prefix='minimax_public_') as temporary,helper.runtime_environment(release/'python_wheels.zip') as runtime:",
         """    with zipfile.ZipFile(portable) as archive:
        wheel_archive = io.BytesIO(archive.read('python_wheels.zip'))
    print('H3_PUBLIC_WHEEL_ARCHIVE_FROM_MEMORY', flush=True)
    with wheel_archive, tempfile.TemporaryDirectory(prefix='minimax_public_') as temporary, helper.runtime_environment(wheel_archive) as runtime:"""),
        ("        v5.apply_h3_text_only_fix(runtime['site'])",
         "        configure_offline_httpcore(runtime, directory)\n"
         "        configure_lazy_accelerate_trackers(runtime, directory)\n"
         "        configure_optional_diffusers_metadata(runtime, directory)\n"
         "        v5.apply_h3_text_only_fix(runtime['site'])"),
    ])
    core_observer = amend_source(payload, "development/runtime/cast_observer_base.py", [
        ("import json\n", "import json\nimport os\n"),
        ("""def mapped_core_paths():
    paths=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        if 'libinfinicore_cpp_api.so' in line:
            paths.add(str(Path(line.split()[-1]).resolve()))
    return sorted(paths)
""", LOADED_LIBRARY_OBSERVATION),
    ], original_core_observer)
    blas_runtime = amend_source(payload, "development/runtime/rocblas_runtime.py", [
        ("from pathlib import Path\n", "from pathlib import Path\n\nfrom cast_observer_base import loaded_library_paths\n"),
        ("""def mapped_blas():
    names = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        path = line.split()[-1]
        if path.startswith('/') and any(part in Path(path).name for part in ('librocblas', 'libhipblas')):
            names.add(str(Path(path).resolve()))
    return sorted(names)
""", """def mapped_blas():
    return loaded_library_paths('librocblas', 'libhipblas')
"""),
    ], original_blas_runtime)
    local_check = amend_source(payload, "development/runtime/local_check.py", [
        ("""        if mapped_core_paths()!=[str(rms/'libinfinicore_cpp_api.so')] or sha256(rms/'libinfinicore_cpp_api.so')!=config['core_sha256']: raise RuntimeError('Wrong core loaded')
""", """        core = rms / 'libinfinicore_cpp_api.so'
        identity = dict(source='dl_iterate_phdr', expected_path=str(core), expected_sha256=config['core_sha256'])
        report['loaded_core_identity'] = identity
        identity['paths'] = mapped_core_paths()
        if identity['paths'] != [str(core)]:
            raise RuntimeError('Wrong core loaded: ' + repr(identity['paths']))
        identity['sha256'] = sha256(core)
        if identity['sha256'] != config['core_sha256']:
            raise RuntimeError('Wrong loaded core SHA-256')
"""),
    ])
    public_cpu_check = amend_source(payload, "development/runtime/cpu_check.py", [
        ("""        import torch
        from PIL import Image
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
        from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
        from infinilm.multimodal.minimax_h3 import MiniMaxH3TransformerRunner
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
""", """        import torch
        from infinilm.multimodal.minimax_h3 import MiniMaxH3TransformerRunner
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
        from PIL import Image
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
        from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
        report['model_import_modules'] = [MiniMaxH3TransformerRunner.__module__,
                                          MiniMaxH3Transformer3DModel.__module__]
"""),
    ], original_cpu_check)
    resident_model = amend_source(payload, "development/runtime/resident_model.py", [
        ("from contextlib import ExitStack\n", "from contextlib import ExitStack, contextmanager\n"),
        ("""            class RequestTimings(original_timing):
                def print_report(self, pipeline_total):
""", """            def log_load_step(stage, event):
                print("H3_PUBLIC_PHASE resident_load", row["case_id"], stage, event, flush=True)

            class RequestTimings(original_timing):
                @contextmanager
                def measure(self, name, *, synchronize=False):
                    during_load = name.startswith("model.")
                    if during_load:
                        log_load_step(name, "BEFORE_ENTRY_SYNC")
                    with super().measure(name, synchronize=synchronize):
                        if during_load:
                            log_load_step(name, "BODY_BEGIN")
                        yield
                        if during_load:
                            log_load_step(name, "BEFORE_EXIT_SYNC")
                    if during_load:
                        log_load_step(name, "COMPLETE")

                def print_report(self, pipeline_total):
"""),
        ("""if __name__ == "__main__":
    raise SystemExit(main())
""", TP8_CCL_PROBE + """

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe-tp8-ccl":
        devices = None
        if len(sys.argv) == 5 and sys.argv[3] == "--devices":
            devices = [int(item) for item in sys.argv[4].split(",") if item.strip()]
        raise SystemExit(probe_tp8_ccl(Path(sys.argv[2]), devices))
    raise SystemExit(main())
"""),
    ])
    supervisor = amend_source(payload, "development/runtime/supervisor.py", [
        ("import os\n", "import os\nimport signal\n"),
        ("""                print('H3_PUBLIC_PHASE resident_weights_and_three_public_generations',flush=True)
                started=time.monotonic()
                code=run([sys.executable,'-u',str(HERE/'resident_model.py'),str(bootstrap),str(setup['release']/'examples/minimax_h3.py')],model_env,directory/'minimax_h3_full.log',limits['model'])
                report.update(model_exit_code=code,model_wall_seconds=time.monotonic()-started)
                from resident_review import review_session
                review=review_session(directory,env,run,limits['inspection'],code)
                report.update(status=review['status'],actual_model_executed=True,actual_h3_calls=review['completed_h3_calls'],
                              first_frame_conditioning_verified=True,resident_review=review)
""", """                matrix_directory = directory / 'ccl_matrix'
                matrix_directory.mkdir()
                baseline_path = matrix_directory / 'baseline.json'
                baseline_log = matrix_directory / 'baseline.log'
                probe_env = dict(model_env, NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='ALL')
                probe_env.pop('NCCL_DEBUG_FILE', None)
                model_entry = [sys.executable, '-u', '-X', 'faulthandler', str(HERE / 'resident_model.py')]
                print('H3_PUBLIC_PHASE tp8_communicator_baseline', flush=True)
                try:
                    bounded_run(model_entry + ['--probe-tp8-ccl', str(baseline_path)], probe_env, baseline_log, 75)
                except RuntimeError:
                    if not baseline_log.with_suffix('.process.json').is_file():
                        raise
                process = json.loads(baseline_log.with_suffix('.process.json').read_text(encoding='utf-8'))
                probe = json.loads(baseline_path.read_text(encoding='utf-8')) if baseline_path.is_file() else {}
                probe_exit = process['returncode']
                passed = (process['status'] == 'ZERO_EXIT' and probe_exit == 0
                          and probe.get('devices') == list(range(8))
                          and probe.get('status') == 'COMM_INIT_AND_DESTROY_PASSED')
                matrix = dict(status='PASSED' if passed else 'BLOCKED',
                              winner=dict(name='baseline', devices=8) if passed else None,
                              matrix_exit_code=probe_exit,
                              probes=[dict(name='baseline', probe_status=probe.get('status'), exit_code=probe_exit,
                                           timed_out=process['timed_out'], wall_seconds=process['wall_seconds'])])
                report['tp8_communicator_matrix'] = matrix
                write_json(matrix_directory / 'ccl_matrix.json', matrix)
                print('H3_PUBLIC_PHASE tp8_communicator_baseline_result', matrix['status'], flush=True)
                if not passed:
                    report['status'] = 'FAILED_PUBLIC_FL2VA'
                    write_json(directory / 'public_fl2va_report.json', report)
                    return 2
                print('H3_PUBLIC_PHASE resident_weights_and_four_public_generations',flush=True)
                started=time.monotonic()
                model_log = directory / 'minimax_h3_full.log'
                model_env.update(NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,ENV,GRAPH,TOPO')
                model_env.pop('NCCL_DEBUG_FILE', None)
                command = model_entry + [str(bootstrap), str(setup['release'] / 'examples/minimax_h3.py')]
                report['model_process_limit_seconds'] = 480
                code = run(command, model_env, model_log, report['model_process_limit_seconds'])
                report.update(model_exit_code=code,model_wall_seconds=time.monotonic()-started)
                if code < 0:
                    failure = dict(returncode=code, signal_number=-code, signal_description=signal.strsignal(-code),
                                   last_load_marker=None, python_fault_header=None, log=model_log.name)
                    with model_log.open(encoding='utf-8', errors='replace') as stream:
                        for line in stream:
                            if line.startswith('H3_PUBLIC_PHASE resident_load '):
                                failure['last_load_marker'] = line.strip()
                            elif line.startswith('Fatal Python error:'):
                                failure['python_fault_header'] = line.strip()
                    report['model_signal'] = failure
                    write_json(directory / 'resident_crash.json', failure)
                from resident_review import review_session
                review=review_session(directory,env,run,limits['inspection'],code)
                report.update(status=review['status'],actual_model_executed=True,actual_h3_calls=review['completed_h3_calls'],
                              first_frame_conditioning_verified=True,resident_review=review)
"""),
    ])
    return [materialize, promotion, install, wheels, staging, core_observer, blas_runtime, local_check, public_cpu_check,
            resident_model, supervisor]


FINAL_PROFILE_ADAPTATIONS = {'development/runtime/configured_case.py': [['fl2va_576x384_124f_10steps', 'fl2va_768x928_124f_50steps'],
                                            ['width=576, height=384, num_frames=124, steps=10, fps=24',
                                             'width=768, height=928, num_frames=124, steps=50, fps=24'],
                                            ['576x384, 124 frames, 10 steps, 24fps is validated',
                                             '768x928, 124 frames, 50 steps, 24fps is supported']],
 'development/runtime/case_contract.py': [['POD_PUBLIC_DOG_FL2VA_TEN_POINTS', 'FINALS_PUBLIC_DOG_FL2VA'],
                                          ['width=576,\n'
                                           '            height=384, frames=124, fps=24, steps=10, seed=42, expected_h3_calls=9',
                                           'width=768,\n'
                                           '            height=928, frames=124, fps=24, steps=50, seed=42, expected_h3_calls=49'],
                                          ['latent_video_shape=[1,24,37,24,36]', 'latent_video_shape=[1,24,37,58,48]'],
                                          ['condition_shape=[1,24,1,24,36], condition_video_rows=216',
                                           'condition_shape=[1,24,1,58,48], condition_video_rows=696'],
                                          ['video_rows=8208, audio_rows=414', 'video_rows=26448, audio_rows=414']],
 'development/runtime/sample_observer.py': [['wanted=dict(height=384,width=576,num_frames=124,num_latent_frames=37,latent_height=24,latent_width=36,num_audio_latents=207,num_condition_video_rows=216,num_condition_audio_rows=0)',
                                             "wanted=dict(height=CASE['height'],width=CASE['width'],num_frames=CASE['frames'],num_latent_frames=CASE['latent_video_shape'][2],latent_height=CASE['latent_video_shape'][3],latent_width=CASE['latent_video_shape'][4],num_audio_latents=CASE['latent_audio_shape'][-1],num_condition_video_rows=CASE['condition_video_rows'],num_condition_audio_rows=0)"]],
 'development/runtime/inspect_run.py': [['[576,384,24.,124]', "[CASE['width'],CASE['height'],CASE['fps'],CASE['frames']]"]],
 'development/runtime/cpu_check.py': [["37,24,36,207,(1,2,2),('first',)",
                                       "*CASE['latent_video_shape'][2:],CASE['latent_audio_shape'][-1],(1,2,2),('first',)"],
                                      ['conditions!=216 or aconditions!=0 or '
                                       '[video.numel(),audio.numel(),txt.numel()]!=[8208,414,text] or list(pos.shape)!=[text+8622,3]',
                                       "conditions!=CASE['condition_video_rows'] or aconditions!=0 or "
                                       "[video.numel(),audio.numel(),txt.numel()]!=[CASE['video_rows'],CASE['audio_rows'],text] or "
                                       "list(pos.shape)!=[text+CASE['video_rows']+CASE['audio_rows'],3]"],
                                      ["scheduler.set_timesteps(10,device='cpu')",
                                       "scheduler.set_timesteps(CASE['steps'],device='cpu')"],
                                      ["len(scheduler.timesteps)!=9:raise RuntimeError('Expected nine actual denoising calls')",
                                       "len(scheduler.timesteps)!=CASE['expected_h3_calls']:raise RuntimeError('Scheduler inference "
                                       "point count differs')"],
                                      ["argv[argv.index('--width')+1]!='576'",
                                       "argv[argv.index('--width')+1]!=str(CASE['width']) or "
                                       "argv[argv.index('--height')+1]!=str(CASE['height']) or "
                                       "argv[argv.index('--steps')+1]!=str(CASE['steps'])"],
                                      ['text_rows=321,video_rows=8208,audio_rows=414,positions=dict(shape=[8943,3]',
                                       "text_rows=321,video_rows=CASE['video_rows'],audio_rows=CASE['audio_rows'],positions=dict(shape=[321+CASE['video_rows']+CASE['audio_rows'],3]"],
                                      ['        for calls in '
                                       "([],[dict(status='PASSED')]*8,[dict(status='PASSED')]*10,[dict(status='PASSED')]*8+[dict(status='FAILED')]):",
                                       "        n=CASE['expected_h3_calls']\n"
                                       "        complete_calls([dict(status='PASSED')]*n)\n"
                                       '        for calls in '
                                       "([],[dict(status='PASSED')]*(n-1),[dict(status='PASSED')]*(n+1),[dict(status='PASSED')]*(n-1)+[dict(status='FAILED')]):"]],
 'development/runtime/mha_contract.py': [['def complete(report,state,config):',
                                          'def complete(report,state,config,expected_h3_calls=9):'],
                                         ["==9,'nine complete H3 calls required'", "==expected_h3_calls,'complete H3 calls required'"],
                                         ["'NINE_MHA_ALL_NINE_H3_CALLS_EIGHT_DEVICE_DISPATCH_VERIFIED',h3_calls=9",
                                          "'NINE_MHA_ALL_H3_CALLS_EIGHT_DEVICE_DISPATCH_VERIFIED',h3_calls=expected_h3_calls"]],
 'development/runtime/mha_model_observer.py': [['from mha_contract import',
                                                'from case_contract import CASE\n\nfrom mha_contract import'],
                                               ['proof=complete(report,state,config)',
                                                "proof=complete(report,state,config,CASE['expected_h3_calls'])"],
                                               ["require(call['index']<=9,'extra H3 call')",
                                                "require(call['index'] <= CASE['expected_h3_calls'], 'extra H3 call')"]],
 'development/runtime/model_wrapper.py': [['media_observer=MediaInputObserver(directory)',
                                           "media_observer=MediaInputObserver(directory,CASE['frames'],(CASE['width'],CASE['height']))"],
                                          ['from vae_silu_inventory import VideoSiluInventory,assess_vae',
                                           'from vae_silu_inventory import VideoSiluInventory\n'
                                           'from vae_silu_contract import assess_final_sync_vae'],
                                          ['proof=assess_vae(audit.report())', 'proof=assess_final_sync_vae(audit.report())']],
 'development/runtime/resident_model.py': [['proof["h3_calls"] != 9 or proof["total_launches"] != 3744',
                                            'proof["h3_calls"] != CASE[\'expected_h3_calls\'] or proof["total_launches"] != '
                                            "CASE['expected_h3_calls'] * 52 * 8"]],
 'development/runtime/resident_review.py': [['from case_contract import complete_calls',
                                             'from case_contract import CASE, complete_calls'],
                                            ['proof = complete(mha, public, config)',
                                             "proof = complete(mha, public, config, CASE['expected_h3_calls'])"],
                                            ['proof["total_launches"] != 3744',
                                             'proof["total_launches"] != CASE[\'expected_h3_calls\'] * 52 * 8'],
                                            ['case["h3_calls"] != 9', 'case["h3_calls"] != CASE[\'expected_h3_calls\']'],
                                            ['completed_h3_calls=9,', "completed_h3_calls=CASE['expected_h3_calls'],"],
                                            ['from decode_phase_contract import assess_decode_phase',
                                             'from decode_phase_contract import assess_decode_phase\n'
                                             'from vae_silu_contract import assess_final_sync_vae'],
                                            ['        validate_model_report(diagnostics, phase_decode=phase)',
                                             '        inventory = json.loads((generation / "compute_inventory.json").read_text())\n'
                                             '        vae_proof = assess_final_sync_vae(inventory)\n'
                                             '        if vae_proof != json.loads((generation / '
                                             '"vae_silu_acceptance.json").read_text()):\n'
                                             '            raise RuntimeError("VAE dispatch review differs from the model\'s recorded '
                                             'proof")\n'
                                             '        validate_model_report(diagnostics, phase_decode=phase, '
                                             'vae_counts=vae_proof["counts"])'],
                                            ['        if phase:\n'
                                             '            inventory = json.loads((generation / "compute_inventory.json").read_text())',
                                             '        if phase:']],
 'development/runtime/host_diagnostics.py': [['def validate_model_report(',
                                              'from case_contract import CASE\n\ndef validate_model_report('],
                                             ["if r['metric'] == 'h3_observed_call') != 9:",
                                              "if r['metric'] == 'h3_observed_call') != CASE['expected_h3_calls']:"],
                                             ['Missing nine H3 diagnostic scopes', 'Missing H3 diagnostic scopes'],
                                             ['def validate_model_report(report, *, phase_decode=False):',
                                              'def validate_model_report(report, *, phase_decode=False, vae_counts=None):'],
                                             ["    required = {('video_vae_encode', metric): 150 for metric in original_metrics}",
                                              '    # Legacy callers can still use the 576x384 fixture. Finals pass both\n'
                                              '    # real dispatch totals from the separate VAE inventory review.\n'
                                              '    if vae_counts is None:\n'
                                              '        vae_counts = dict(video_vae_encode=150, video_vae_decode=1512)\n'
                                              "    if (set(vae_counts) != {'video_vae_encode', 'video_vae_decode'}\n"
                                              '            or any(type(value) is not int or value <= 0 for value in '
                                              'vae_counts.values())):\n'
                                              "        raise RuntimeError('Missing independently reviewed VAE dispatch counts')\n"
                                              "    required = {('video_vae_encode', metric): vae_counts['video_vae_encode'] for "
                                              'metric in original_metrics}'],
                                             ["('video_vae_decode', 'silu_native_host_dispatch'): 1512,",
                                              "('video_vae_decode', 'silu_native_host_dispatch'): vae_counts['video_vae_decode'],"],
                                             ["{('video_vae_decode', metric): 1512 for metric in original_metrics}",
                                              "{('video_vae_decode', metric): vae_counts['video_vae_decode'] for metric in "
                                              'original_metrics}']],
 'development/runtime/resident_vae_ab.py': [['STREAM_POLICY = ', 'from case_contract import CASE\n\nSTREAM_POLICY = '],
                                            ['PLAN = ((DECODE_MODE, False), *((DECODE_MODE, True) for _ in range(3)))',
                                             'PLAN = ((DECODE_MODE, False),)'],
                                            ['len(h3) != 9', "len(h3) != CASE['expected_h3_calls']"],
                                            ['medians = {k: median(s["seconds"][k] for s in samples if s["timed"]) for k in '
                                             'samples[0]["seconds"]}',
                                             'medians = {}  # The single final request is cold.']],
 'development/runtime/supervisor.py': [['resident_weights_and_four_public_generations', 'final_weights_and_one_complete_generation'],
                                       ["report['model_process_limit_seconds'] = 480",
                                        "report['model_process_limit_seconds'] = 1430"]],
 'development/multicase/materialize.py': [['generation_profile_changed=False', 'generation_profile_changed=True']],
 'development/multicase/tile64_materialize.py': [["'cpu_check.py','tile64_overlay.py'",
                                                  "'cpu_check.py','inspect_run.py','sample_observer.py','tile64_overlay.py'"],
                                                 ["'cpu_check.py','inspect_run.py','sample_observer.py','tile64_overlay.py'",
                                                  "'cpu_check.py','inspect_run.py','sample_observer.py','vae_silu_contract.py','tile64_overlay.py'"]],
 'development/multicase/run_one.py': [['    spec.loader.exec_module(module)\n',
                                       "    source = entry.read_text(encoding='utf-8')\n"
                                       "    old = 'deadline=time.monotonic()+1100'\n"
                                       '    if source.count(old) != 1:\n'
                                       "        raise RuntimeError('Cannot apply final supervisor deadline')\n"
                                       "    source = source.replace(old, 'deadline=time.monotonic()+1685')\n"
                                       "    source = source.replace('Public case exceeded 1100 seconds', 'Final case exceeded 1685 "
                                       "seconds')\n"
                                       "    exec(compile(source, str(entry), 'exec'), module.__dict__)\n"],
                                      ['    group = install_launch_group(module)',
                                       '    group = install_launch_group(module)\n'
                                       '    group.update(original_phase_budgets_unchanged=False, supervisor_timeout_seconds=1685)']],
 'development/runtime/vae_silu_contract.py': [['def assess_vae(report, *, expected=None):',
                                               'def assess_final_sync_vae(report):\n'
                                               '    """Check the finals encode count and each real dispatch across both VAE '
                                               'phases."""\n'
                                               "    counts = report['video_vae_silu_counts']\n"
                                               "    decode_count = counts.get('video_vae_decode')\n"
                                               '    if type(decode_count) is not int or decode_count <= 0:\n'
                                               "        raise RuntimeError('Missing real finals VAE decode SiLU launches')\n"
                                               '    # The first finals run established 500 encode calls for this exact image and '
                                               'shape.\n'
                                               '    proof = assess_vae(report, expected=dict(video_vae_encode=500, '
                                               'video_vae_decode=decode_count))\n'
                                               "    return dict(proof, status='FINAL_SYNC_VIDEO_VAE_SILU_DISPATCH_VERIFIED',\n"
                                               '                '
                                               "decode_count_basis='PER_OPERATION_NATIVE_COUNTERS_AND_HOST_PHASE_CROSSCHECK')\n"
                                               '\n'
                                               '\n'
                                               'def assess_vae(report, *, expected=None):']]}


def prepare_final_profile(payload):
    """Apply case-specific host checks after authenticating the V56 release."""
    with zipfile.ZipFile(payload / "parent/runtime/runtime_template.zip") as template:
        frozen = {name: template.read(name) for name in ("sample_observer.py", "inspect_run.py", "vae_silu_contract.py")}
    changes = []
    for name, replacements in FINAL_PROFILE_ADAPTATIONS.items():
        changes.append(amend_source(payload, name, replacements, frozen.get(Path(name).name)))
    return changes


def inner_evidence(directory, env_root):
    log_path = directory / "worker.log"
    if not log_path.is_file():
        return None
    matches = [line.partition(" ")[2] for line in log_path.read_text(errors="replace").splitlines()
               if line.startswith("H3_PUBLIC_EVIDENCE_DIRECTORY ")]
    if len(matches) != 1:
        return None
    path = Path(matches[0]).resolve()
    if path.parent != (env_root / "toolchain_offline_runs").resolve():
        raise RuntimeError("Inner run marker points outside the known runs directory")
    return path


def archive_run(directory, inner, result):
    stream = result.open("xb")
    try:
        with stream:
            write_archive(directory, inner, stream)
    except BaseException:
        try:
            result.unlink(missing_ok=True)
        except OSError as error:
            print("H3_RESIDENT_V56_INCOMPLETE_ZIP_CLEANUP_ERROR", result, repr(error), flush=True)
        raise


def write_archive(directory, inner, stream):
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.is_symlink():
                archive.write(path, path.relative_to(directory).as_posix())
        for name, evidence in inner.items():
            prefix = f"{name}/"
            if evidence is None:
                continue
            inner_zip = evidence.with_suffix(".zip")
            if zipfile.is_zipfile(inner_zip):
                archive.write(inner_zip, prefix + "generation_evidence.zip", compress_type=zipfile.ZIP_STORED)
            elif evidence.is_dir():
                for path in sorted(evidence.rglob("*")):
                    if path.is_file() and not path.is_symlink():
                        archive.write(path, prefix + "partial_generation/" + path.relative_to(evidence).as_posix())


def bootstrap_dtk():
    """Reproduce the original entry bootstrap: apply /opt/dtk/env.sh before any GPU import."""
    import subprocess

    if os.environ.get("MINIMAX_PUBLIC_DTK_READY") == "1":
        try:
            return json.loads(os.environ.get("MINIMAX_DTK_ENV_DIFF") or "{}")
        except ValueError:
            return dict(status="ALREADY_READY", diff_unreadable=True)
    detail = dict(status="NOT_APPLIED", script="/opt/dtk/env.sh")
    try:
        probe = subprocess.run(["/bin/bash", "-c", "set -e; . /opt/dtk/env.sh >/dev/null; env -0"],
                               capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        detail.update(error=repr(error)[:600])
        return detail
    if probe.returncode != 0:
        detail.update(returncode=probe.returncode,
                      error=probe.stderr.decode("utf-8", "replace")[-600:])
        return detail
    captured = {}
    for item in probe.stdout.decode("utf-8", "replace").split("\0"):
        if "=" in item:
            key, value = item.split("=", 1)
            captured[key] = value
    changed = {key: value for key, value in captured.items() if os.environ.get(key) != value}
    environment = dict(os.environ)
    environment.update(captured)
    environment["MINIMAX_PUBLIC_DTK_READY"] = "1"
    environment["MINIMAX_DTK_ENV_DIFF"] = json.dumps(dict(
        status="APPLIED", changed_keys=sorted(changed),
        library_path_changed="LD_LIBRARY_PATH" in changed))[:6000]
    print("H3_RESIDENT_DTK_BOOTSTRAP", environment["MINIMAX_DTK_ENV_DIFF"], flush=True)
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], environment)



V56_RELEASE_ID = 'RESIDENT_H3_ADALN_AB_V56'
V56_EXTENSION_SHA = '068cd1087202cef634430dc5fcbb0ae9211e93493525d2be6f8df6c311f672ed'
V56_KERNEL_SHA = {'adaln': 'dfcfedd8cad10a45403ed2e990e7ea4c679f0ea13a919e2319e0c9e9f0de93de', 'gated_residual': 'd725f9930588f6fcf308f676665c24f6cad107f8459b0dec57ba4cdc935ba843'}


def native_assets(payload, manifest):
    root = payload / "adaln_v56_native"
    native = manifest["v56_comparison"]
    if (manifest["release_id"] != V56_RELEASE_ID or native["modes"] != list(POLICIES)
            or native["case_count_per_arm"] != 4 or native["official_evaluation_modified"] is not False
            or native["model_extension_sha256"] != V56_EXTENSION_SHA
            or file_sha(root / "_infinilm.cpython-311-x86_64-linux-gnu.so") != V56_EXTENSION_SHA
            or native["kernel_sha256"] != V56_KERNEL_SHA):
        raise RuntimeError("V56 native release manifest differs")
    for name, digest in V56_KERNEL_SHA.items():
        if file_sha(root / "kernels" / name / "kernel.hsaco") != digest:
            raise RuntimeError(f"V56 {name} compiled kernel identity differs")
    return root


def run_case(directory, env_root, project, portable, frame, record, deadline):
    name = "baseline"
    directory.mkdir()
    with TemporaryDirectory(prefix=f"minimax_v56_{name}_") as temporary:
        payload = Path(temporary)
        manifest = unpack_release(project, payload)
        assets = native_assets(payload, manifest)
        save(directory / "release_manifest.json", manifest)
        save(directory / "host_io_adaptation.json", dict(portable_zip=str(portable), wheel_archive_storage="MEMORY",
             loaded_library_observation="dl_iterate_phdr", source_changes=prepare_portable_io(payload, portable) + prepare_final_profile(payload)))
        sys.path.insert(0, str(payload / "development/runtime"))
        try:
            from platform_runtime import IDENTITY_ENV, check_inherited_runtime, configure_child
        finally:
            sys.path.pop(0)
        runtime = check_inherited_runtime()
        save(directory / "inherited_runtime.json", runtime)
        child_env = configure_child(dict(os.environ, **{IDENTITY_ENV: json.dumps(runtime)},
                                         MINIMAX_PUBLIC_DTK_READY="1", MINIMAX_CONFIGURED_OWNED_GROUP="1",
                                         MINIMAX_RESIDENT_PORTABLE_ZIP=str(portable), MINIMAX_V44_STREAM_POLICY="sync",
                                         MINIMAX_V56_MODE=name, MINIMAX_V56_ASSETS=str(assets),
                                         MINIMAX_V56_EXTENSION_SHA=V56_EXTENSION_SHA))
        configuration = directory / "configuration.json"
        save(configuration, dict(schema_version=1, profile=FINAL_PROFILE,
             generation=FINAL_GENERATION,
             model_path=MODEL_PATH, diagnostics="host", on_error="stop",
             cases=[dict(id="resident_public", first_frame=str(frame), text="A dog falls asleep",
                         seed=42, expected_image_sha256=IMAGE_SHA)]))
        sys.path.insert(0, str(payload))
        try:
            from process_control import run
        finally:
            sys.path.pop(0)
        command = [sys.executable, "-u", str(payload / "worker.py"),
                   "--variant-root", str(payload), "--config", str(configuration),
                   "--case-directory", str(directory / "materialized_case"), "--env-root", str(env_root)]
        print("H3_RESIDENT_V56_ARM_BEGIN", name, flush=True)
        remaining = deadline - time.monotonic()
        if remaining < 1:
            raise RuntimeError("Platform budget exhausted during staging")
        worker = run(command, directory / "worker.log", remaining, env=child_env)
        record["worker"] = worker
    inner = inner_evidence(directory, env_root)
    if inner is not None:
        record["inner_directory"] = str(inner)
        print("H3_RESIDENT_V56_ARM_DIRECTORY", name, inner, flush=True)
    if worker["status"] != "ZERO_EXIT" or inner is None:
        raise RuntimeError(f"{name} worker {worker['status']} ({worker['returncode']})")
    review = json.loads((inner / "resident_review.json").read_bytes())
    overlay = json.loads((inner / "mha_core_overlay.json").read_bytes())
    if (review["status"] != ARM_SUCCESS or review["stream_policy"] != "sync" or review["complete_cases"] != 1
            or review["completed_h3_calls"] != EXPECTED_H3 or review["mha_launches"] != EXPECTED_MHA
            or overlay["core_sha256"] != "ab4240894cfd0c686df3303a790c9c82331cd1603dd71092b21da1d771372db4"
            or overlay["query64_kernel_sha256"] != "7f901516c3dfae67243ff96802192e7aaff43582d2a668d25a651c972f265a9f"):
        raise RuntimeError(f"{name} full resident workload or active C64K64 identity differs")
    report = json.loads((inner / "resident_vae_reuse_sync_arm.json").read_bytes())
    if (report["stream_policy"] != "sync" or report["distinct_actual_streams"] != review["distinct_actual_streams"]
            or [r["timed"] for r in report["samples"]] != [False]):
        raise RuntimeError(f"{name} stream statistics or sample order differs")
    session = json.loads((inner / "resident_session.json").read_bytes())
    if (session["v56_native"]["mode"] != name or session["v56_native"]["extension_sha256"] != V56_EXTENSION_SHA
            or any(case["v56_native_counts"] != [[0, 0] for _ in range(8)]
                   for case in session["cases"])):
        raise RuntimeError("V56 native extension or GPU dispatch evidence differs")
    record["native_fusion"] = dict(identity=session["v56_native"],
                                   per_case={case["case_id"]: case["v56_native_counts"] for case in session["cases"]})
    record.update(status=ARM_SUCCESS, review=review)
    row = review["reviewed"][0]
    video = inner / row["relative_output"]
    if file_sha(video) != row["video_sha256"]:
        raise RuntimeError("Inspected MP4 bytes changed")
    shutil.copyfile(video, directory.parent / "fl2va_768x928_50steps.mp4")
    generation = video.parent
    for filename in ("output_inspection.json", "host_diagnostics.json", "mha_model_acceptance.json"):
        shutil.copyfile(generation / filename, directory.parent / filename)
    record["final_video_sha256"] = row["video_sha256"]
    return report["samples"][0]


def main():
    print(ENTRY_MARKER, flush=True)
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--first-frame", type=Path, help="Path to the identical organizer-provided public JPEG")
    parser.add_argument("--input-dir", type=Path, help="Location of the paired ZIPs")
    parser.add_argument("--check-inputs", action="store_true", help="Verify only the paired ZIPs")
    args = parser.parse_args()
    if sys.platform != "linux" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use the platform Linux/Python 3.11 runtime")
    dtk = bootstrap_dtk()
    env_root = Path(os.environ["IFAB_AFS_HOME"]).resolve(strict=True)
    run_id = datetime.now(timezone.utc).strftime("final_fl2va_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    directory = env_root / "resident_fl2va_runs" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    result = env_root / "outputs" / f"{run_id}.zip"
    print("H3_FINAL_FL2VA_RUN_DIRECTORY", directory, flush=True)
    record = dict(run_id=run_id, status="FAILED", dtk_bootstrap=dtk, expected_bundle_sha256=BUNDLE_SHA,
                  expected_environment_sha256=ENV_BUNDLE_SHA, target_cards=8, platform_limit_seconds=1800,
                  worker_deadline_from_entry_seconds=WORKER_DEADLINE, model_process_limit_seconds=MODEL_TIMEOUT,
                  entry_marker=ENTRY_MARKER, generation=dict(FINAL_GENERATION, seed=42, text="A dog falls asleep"),
                  reference_similarity_measured=False,
                  evidence_zip_destination=str(result), official_acceptance_confirmed=False, arms={})
    lock = env_root / ".configured_session.lock"
    lock_owned = False
    inner = {}
    try:
        result.parent.mkdir(exist_ok=True)
        record["entry_source_sha256"] = record_entry(directory)
        print("H3_RESIDENT_PRE_DTK_ENTRY_SHA256", record["entry_source_sha256"], flush=True)
        project, portable = locate_inputs(env_root, directory, args.input_dir)
        if not project or not portable:
            record["status"] = "BLOCKED_INPUT_LOCATIONS"
            return 2
        if args.check_inputs:
            record["status"] = INPUTS_VERIFIED
            return 0
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        record["file_size_limit_bytes"] = dict(soft=soft, hard=hard)
        record["status"] = "BLOCKED_ENVIRONMENT_READINESS"
        with (Path(MODEL_PATH) / "diffusers/model_index.json").open("rb") as stream:
            if not stream.read(1):
                raise RuntimeError("Designated model index is empty")
        frame = public_frame(env_root, directory, args.first_frame)
        record["status"] = "FAILED"
        with lock.open("x", encoding="utf-8") as stream:
            lock_owned = True
            json.dump(dict(pid=os.getpid(), run_id=run_id, scope="FINAL_FL2VA"), stream)
        arm = record["arms"].setdefault("baseline", dict(status="STARTED"))
        try:
            sample = run_case(directory / "baseline", env_root, Path(project), Path(portable), frame,
                              arm, started + WORKER_DEADLINE)
        except BaseException:
            arm["status"] = "FAILED"
            raise
        record.update(status=SUCCESS, complete_cases=1, completed_h3_calls=EXPECTED_H3,
                      mha_launches=EXPECTED_MHA, cold_request=sample,
                      video_sha256=arm["final_video_sha256"])
    except BaseException as error:
        record.update(error=repr(error), traceback=traceback.format_exc())
        print(record["traceback"], flush=True)
    finally:
        for name in record["arms"]:
            try:
                inner[name] = inner_evidence(directory / name, env_root)
                if inner[name] is not None:
                    record["arms"][name]["inner_directory"] = str(inner[name])
                    if record["arms"][name]["status"] != ARM_SUCCESS:
                        print("H3_RESIDENT_V56_ARM_DIRECTORY", name, inner[name], flush=True)
            except Exception as error:
                record["arms"][name]["inner_evidence_error"] = repr(error)
        if lock_owned:
            try:
                lock.unlink(missing_ok=True)
            except OSError as error:
                record.update(status="FAILED", lock_cleanup_error=repr(error))
                print("H3_RESIDENT_V56_LOCK_CLEANUP_ERROR", repr(error), flush=True)
        record["entry_to_archive_start_seconds"] = time.monotonic() - started
        save(directory / "entry_report.json", record)
        print("H3_FINAL_FL2VA_STATUS", record["status"], flush=True)
        try:
            archive_run(directory, inner, result)
        except OSError as error:
            print("H3_RESIDENT_V56_ARCHIVE_ERROR", result, repr(error), flush=True)
            return 2
        print("H3_FINAL_FL2VA_EVIDENCE_ZIP", result, flush=True)
        print("H3_FINAL_FL2VA_ENTRY_WALL_SECONDS", time.monotonic() - started, flush=True)
    return 0 if record["status"] == SUCCESS else 2


if __name__ == "__main__":
    raise SystemExit(main())
