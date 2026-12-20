# Blender -> Unreal Engine 5.6 Exporter (`pianist/ue56_export`)

将本项目的任意烘焙场景（`performer.blend` 或精修展示 `.blend`）**无损导出**为 **Unreal Engine 5.6 (Interchange)** 标准化英文资产包，并自动生成 **UE 5.6 Editor 一键导入 + 60 fps Level Sequence 组装脚本**，附带**无需本机 UE 即可运行的离线四重回导自检**。

> **设计原则**：对原 `.blend` 严格只读（绝不改写源场景、原始贴图或音频），与 `performer/`、`planner/` 零耦合，所有产物仅写入 `--output` 指定目录。

## 一行命令导出（在 `pianist/` 目录下运行）

```bash
blender -b ../output/your_piece/performer.blend --python-exit-code 1 \
    --python ue56_export/export_to_ue56.py -- --output /path/to/UE_Exports/your_piece
```

Windows PowerShell 示例（建议使用纯英文输出路径）：

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background "..\output\your_piece\performer.blend" --python-exit-code 1 --python ue56_export\export_to_ue56.py -- --output "C:\UE_Exports\your_piece"
```

## 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--output <dir>` | 必填 | 输出目录（自动生成 `character/`、`piano/`、`props/`、`textures/`、`audio/`、`ue56_import.py`、`manifest.json`、`README_UE56.md`） |
| `--name <ascii>` | 自动推断 | 英文资产前缀（如 `AMA_Furina`） |
| `--mode` | `skeletal` | `skeletal`（默认，FBX 骨骼+Morph+单骨骼钢琴，体积轻）；`cache`（角色 Alembic `.abc` 保留布料/GN 形变 + FBX 钢琴）；`both`（两者全出） |
| `--fps` | `60` | 目标帧率（默认 60 fps 完整保留算法 60 Hz 半帧触键精度） |
| `--start` / `--end` | 全曲 | 可选时间切片（秒），适合快速试导或仅导出精彩片段的 Alembic 缓存 |
| `--keep-bone-names` | 关（默认转英文） | 如需保留原日文/中文骨名可加此开关（默认自动转 UE 友好英文并输出 `bone_map.json` 对照） |
| `--no-props` / `--no-cameras` / `--no-audio` | 关 | 按需跳过静态道具 / 动画相机 / WAV 音频提取 |
| `--no-verify` | 关（默认开启自检） | 跳过导出后的空场景 FBX 回导毫米级校验 |

## 在 UE 5.6 中导入（零基础 3 步）

1. 在 UE 5.6 菜单 `Edit -> Plugins` 中确认开启 **`Python Editor Script Plugin`** 与 **`Sequencer Scripting`**（若包含 `.abc` 缓存再开启 **`Alembic Geometry Cache Importer`**）。
2. 在 UE 5.6 顶部菜单点击 **`Tools -> Execute Python Script...`**，选中导出目录中的 **`ue56_import.py`**。
3. 打开 Content Browser 自动生成的 **`/Game/PianoMotion/<Name>/LS_<Name>`**，按空格键即可看到 **角色 + 88 键钢琴 + 踏板 + 琴凳 + 音频** 60 fps 精确同步播放（也可按导出包内的 `README_UE56.md` 手动拖入）。

## 模块清单

- `export_to_ue56.py` — Blender 5.x 主导出脚本（厘米原生 `UnitScaleFactor=1.0`、60 fps 逐帧世界矩阵反解烘焙、259 件钢琴自动合装单骨骼 `SK_Piano`、MMD 材质桥接 Principled BSDF + PNG、同步 WAV 切片）
- `verify_ue56_export.py` — 离线四重闭环自检器（二进制 FBX 头检查 + 空场景 Blender 回导角色/88 键世界坐标毫米级误差比对 + 贴图/音频对齐 + `ue56_import.py` AST 语法检查）
- `fbx_inspector.py` — 纯 Python 零依赖二进制 FBX 7.4+ 元数据解析器
- `bone_names.py` — MMD → UE 英文骨骼/Morph Target 映射及安全 ASCII 规范化
- `ue56_script_gen.py` — 自动生成 UE 5.6 `ue56_import.py` 与 `README_UE56.md`
