# 嵩山杯 MiniMax-H3 决赛适配

爱吃青菜队 · 闫胡凯、黄鑫娅、倪典

本项目在单节点 8 张 BW（gfx936）上执行完整 FL2VA。决赛入口使用指定模型、公开首帧、提示词 `A dog falls asleep`、seed 42、宽 768、高 928、124 帧、24 fps 和 50 步。便携环境中的原始调度器按 50 个采样点执行 49 次 H3 前向。候选使用原 AdaLN 和同步 VAE 路径，BF16 D=128 的 H3 注意力走九齿 C64K64。

仓库按初赛工程结构提供 `reproduce.sh`、`build.py`、`run.py`、`verify.py` 等入口，但决赛的平台运行仍遵守“一个运行 Python 文件”的约束：**只上传 `run.py`、首帧和两份运行 ZIP，其余 Python 只用于本地构建、校验和复核。**

## 目录与入口

| 路径 | 用途 |
| --- | --- |
| `reproduce.sh` | 一键复现：依赖校验、可选源码构建、平台输入、运行、结果复核和官方比较 |
| `run.py` | 平台唯一运行入口；校验两份 ZIP 与首帧后执行 8 卡 FL2VA。内容来自已实测 V2 入口，文件名统一为 `run.py` |
| `build.py` | 初赛式本地离线构建入口：`prepare`/`native`/`operators`/`v56`/`all`。平台不执行 |
| `verify.py` | 本地交付完整性校验：`submission_manifest.json`、三个 ZIP 的内部清单和 SHA256；不运行 GPU |
| `prepare_dependencies.py` | 从仓库内 `environment/final_dependencies.zip` 恢复初赛式离线构建依赖；不联网 |
| `review_result.py` | 对结果 ZIP 做结构、CRC、MP4 SHA 和计数复核；不重新跑模型 |
| `compare_fl2va_saved.py` | 转调 `tools/minimax_h3_compare.py` 做官方 FL2VA 视频比较 |
| `config/` | 构建输入、运行依赖、公开首帧身份和运行身份 |
| `assets/Golde33443.jpg` | 组织方公开首帧原件；上传平台时放到 `input/` 根目录并保持文件名 |
| `examples/` | 决赛候选 MP4、决赛运行摘要和 V58 开发对照摘要 |
| `environment/` | 自包含离线构建依赖 `final_dependencies.zip` 及校验清单 |
| `runtime/` | 两份运行 ZIP、resident `release_manifest`，以及原始入口/集成清单/运行模板 |
| `source/` | 完整原生源码快照、九齿算子、补丁和 V56 AdaLN 实验源码 |
| `tools/` | 保持原字节的 InfiniLM FL2VA 视频比较脚本 |
| `submission_manifest.json` | 除自身外的全部交付文件路径、字节数和 SHA256，以及运行与验收状态 |
| `offline_assets.json` | 离线构建依赖归档及 19 个文件的路径、大小和 SHA256；不参与平台运行 |

## 与初赛脚本的对应

| 初赛脚本 | 决赛脚本 | 差异 |
| --- | --- | --- |
| `build.py` | `build.py` | 决赛构建只在本地离线执行；`prepare`、`native`、`operators`、`v56`、`all` 阶段与初赛保持一致 |
| `run.py` | `run.py` | 决赛入口为单文件，内部完成 ZIP 定位、SHA 校验、解包和运行编排 |
| `verify.py` | `verify.py` | 检查最终交付清单和三个 ZIP 的内部清单，不做 GPU 执行 |
| `prepare_dependencies.py` | `prepare_dependencies.py` | 从仓库内 `environment/final_dependencies.zip` 恢复固定的构建依赖 |
| `review_result.py` | `review_result.py` | 复核结果 ZIP 的结构、CRC、MP4 SHA 和 H3/MHA 计数 |
| `compare_fl2va_saved.py` | `compare_fl2va_saved.py` | 保持为官方比较脚本的薄包装 |

## 决赛平台复现

1. 选用 8 卡整节点、Linux Python 3.11 和与赛题匹配的 DTK，作业预算 1800 秒。
2. 克隆后先取回 Git LFS 文件：
   ```bash
   git lfs install
   git lfs pull
   ```
3. 恢复初赛式离线构建依赖（仅本地构建需要，平台运行不执行）；依赖包已在仓库 `environment/` 内：
   ```bash
   python3.11 prepare_dependencies.py --archive environment/final_dependencies.zip
   python3.11 prepare_dependencies.py --check
   ```
4. 也可以直接执行一键脚本：
   ```bash
   bash reproduce.sh
   ```
   手工整理平台 `input/` 的布局如下：
   ```text
   input/
   ├─ run.py
   ├─ Golde33443.jpg
   └─ runtime/
      ├─ minimax_h3_portable_v1.zip
      └─ minimax_h3_resident_adaln_ab_v56_project.zip
   ```
   `Golde33443.jpg` 必须在 `input/` 根目录并保持文件名；两份 ZIP 可放在 `input/runtime/`，入口会扫描该目录。
5. Bash 中只运行：
   ```bash
   python3.11 "$IFAB_AFS_HOME/input/run.py"
   ```

入口自动校验两份 ZIP 与首帧，并载入平台指定共享权重。它要求：

- `IFAB_AFS_HOME` 已设置且可写；
- `/opt/dtk/env.sh` 可用；
- 平台提供厂商 PyTorch `2.9.0+das.opt1.dtk2604`、HIP `6.3.26093` 和 8 张 gfx936；
- 共享权重位于 `/public/home/aclsylqidf/shared/MiniMax-H3`。

模型权重、DTK、驱动和厂商 PyTorch 不打进仓库 ZIP；它们和初赛一样由平台提供。

`outputs/final_fl2va_*.zip` 包含候选 MP4、输出检查、主机端诊断、八卡 MHA 实际派发证据与完整内层日志。保留同时打印的控制台日志。平台时间超限或写盘失败时，使用 `H3_FINAL_FL2VA_RUN_DIRECTORY` 对应运行目录与日志定位。

## 本地完整性校验

```bash
python3.11 verify.py --output work/integrity.json
```

该命令只读文件和 ZIP，不启动模型。`--quick` 只核对 `submission_manifest.json`。也可以先检查准备用输入的身份：

```bash
python3.11 prepare_dependencies.py --check
```

## 本地离线构建

平台运行不需要执行构建。构建流程与初赛一致，使用 `prepare`、`native`、`operators`、`v56`、`all` 阶段：

```bash
python3.11 build.py --workdir work/build --stage all --jobs 2
```

`prepare` 解包源码、离线 Python、构建工具和 NineToothed 工具链；`native` 构建 InfiniCore/InfiniLM 并应用 C64K64 核心补丁；`operators` 构建七项九齿对象和宿主桥；`v56` 重建 V56 原生扩展。整个过程不执行 GPU 或模型，结果写入 `work/build` 和 `build_report.json`。

该构建使用固定的 `source/native_sources.zip`、`source/operators/` 和 `source/v56/`，以及从仓库内 `environment/final_dependencies.zip` 恢复的离线依赖。平台运行仍使用 `runtime/` 中已冻结并通过 SHA 校验的项目 ZIP；重建产物是本地审计材料，不会自动替换平台输入。

## 结果复核与视频比较

```bash
python3.11 review_result.py \
  --result /actual/path/final_fl2va_xxx.zip \
  --bundle runtime/minimax_h3_resident_adaln_ab_v56_project.zip \
  --portable runtime/minimax_h3_portable_v1.zip \
  --output work/result_review.json
```

`review_result.py` 只复核结果 ZIP 的结构、CRC、MP4 SHA 和 H3/MHA 计数，不重新生成视频，也不替代正式质量验收。

需要组织方认可、与决赛输入和规格一致的参考视频：

```bash
python3.11 compare_fl2va_saved.py \
  --reference-video "$REFERENCE_MP4" \
  --candidate-video examples/fl2va_768x928_50steps.mp4 \
  --output-dir "$COMPARE_DIR"
```

保留原始 Size、Length 和 Average SSIM 输出，以及两个 MP4 的 SHA256。没有匹配参考视频时不宣称相似度或正式加速比。

## 构建与源码

- `source/` 保存基础源码快照、初赛适配补丁、七项九齿算子、决赛 C64K64 注册补丁及 V56 融合实验源码。
- `config/` 保存构建输入、版本约束、运行依赖、原始运行身份和公开首帧身份。构建使用 x86_64 Linux DTK、Python 3.11、gfx936 与 PyTorch CXX11 ABI；平台执行上传产物。
- `submission_manifest.json` 记录除自身外的交付文件名和内容 SHA256；`tools/minimax_h3_compare.py` 保留 InfiniLM 比较脚本原字节。
- 主工程、InfiniCore、InfiniLM、九齿代码的公开仓库、branch 和 commit 以发布后填入指定报告的链接为准。

## 开发验证

V58 在 576×384、10 步的开发规格下完成原路径与融合路径各四例。融合组热请求中位数从 49.387 秒降至 44.641 秒，但第 4 例从去噪张量至 MP4 出现差异。此前 V57 组合试验在解码前出现非有限 H3 输出。决赛候选保持原 AdaLN 与同步解码。决赛首轮的观察器在第 10 次 H3 前拒绝继续，前 9 次实际 H3 已核验。V2 由决赛配置驱动 MHA 次数检查，并交叉核验当前分辨率的 VAE 派发。V2 已完成决赛规格生成。

## 决赛实测

- 平台运行 final_fl2va_20261201T141710Z_162ad329 完成一例 FL2VA。实际 49 次 H3 前向、20,384 次九齿 MHA、500 次视频 VAE 编码和 5,040 次视频 VAE 解码 SiLU。
- 候选 MP4 `examples/fl2va_768x928_50steps.mp4` 已独立解码核验 768×928、124 帧、24 fps、H.264 及 32 kHz 双声道 AAC。
- 冷请求 1074.52 秒，CLI 端到端 1045.26 秒，H3 944.45 秒，入口至开始归档 1413.58 秒。显存的 HIP 设备级快照和 PyTorch 分配器口径分别见 `examples/final_fl2va_run_summary.json`。
- 正式比较等待匹配的 PyTorch 参考视频。同规格的加速比尚未测量。
