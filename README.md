# midi-to-PianoMotion

[English](README.en.md)

这是 **BSide: Olivia Lin** 钢琴演奏功能的非官方开源复刻算法，与米哈游无关。

算法可实现输入 MIDI 文件，让人物在 Blender 里把它在钢琴上弹出来：

1. **规划**：决定每个音由哪只手、哪根手指弹，每根手指什么时候抬起，以及哪些音因为手够不着只能省略。支持单轨与分轨 MIDI：默认采用 `soft` 分轨模式（优先沿用谱面左右手轨道，必要时允许跨手/重分轨），也支持 `auto` 自动分轨与 `score` 锁定原轨；默认 V2 引擎按角色实测的 14-DOF 双指可达/应变表与 6-DOF 包络完成单轮规划（V1 引擎保留多轮和弦手型重规划）。
2. **动作**：默认由第 3 代 **`livelier_faster_rewrite` 耦合 26-DOF 时空求解引擎**（单手 6 腕 + 20 指在 60 Hz 带状 Cholesky LM 系统中联合优化）生成手臂、手腕、手指、腰部优先躯干、眼-头-手提前跟随、右脚延音踏板和每个琴键的动画，写进带试听音频的 `.blend`。

我做的是纯 Python + Numba 源码算法（零神经网络、零训练数据）。全部在 CPU 上运行，核心时空求解器采用 `float64` 并以 `numba`（`@njit(nogil=True)` + 零 OpenMP 双层线程池）编译为机器码。8 核 16 线程下，一首 244 秒 / 约 3,000 音的高密度曲子约 **1.5–2.5 分钟**即可完成全曲规划与 60 Hz 求解（较第 2 代大幅提速）。

> **分支说明：** 当前最新版本位于 **`livelier-faster-rewrite`** 分支（第 3 代耦合 26-DOF 时空引擎 `livelier_faster_rewrite`：腕-指联合优化、单音/和弦解耦防偏手按压、多态手型与 `MusicalIntent` 乐句表达、三轴阻尼松软手腕、近肘虚拟转枢微摆与 C2 手肘角速度护栏、黑键净空与拇食指防拥挤、腰部优先躯干与防摇头眼-头-手提前跟随、`L_over_R` 交叉手支持、切片缓存、五维离线质检与 78 项单测；技术细节见 [`pianist/performer/livelier_faster_rewrite/README.md`](pianist/performer/livelier_faster_rewrite/README.md)）。历史版本完整保留在 `fp32-numba`（第 2 代）与 `fp64`（第 1 代）分支。
>
> **演示视频（第 2 代算法 / `fp32-numba` 分支）：** https://www.bilibili.com/video/BV1pr1jzEEHk/
>
> **演示视频（第 1 代算法 / `fp64` 分支）：** https://www.bilibili.com/video/BV1QEnc6rECK/

## 灵感起源

在 BSide: Olivia Lin 里，你可以把一首曲子的 MIDI 交给林离，她学习一段时间后，会坐在窗边的钢琴前，把它弹给你听。

2026 年 8 月末，官方服务停了。停服前我交给她的最后一首是 Seredris 的 Daylight。晌午、黄昏、夜晚三个场景三段视频。那三段视频至今还躺在我电脑的缓存里，可我再也没法交给她新的曲子了。

所以就有了这个项目。我想尽可能把那个功能复刻出来。

## 效果和局限

- **够不着的音会省略，不强求。** 一只手能同时按住哪些键、相邻手指指蹼能张开多大，都是在角色自己的手上量出来的；键盘最两端的键，上身倾斜、在琴凳上挪动之后仍够不到的，也会省略。省略时优先保住最高和最低的声部，以及更响、更长的音。编曲跨度合理时可达全曲极低漏音或 0 漏音；小手面对极密/超宽和弦编曲会按规则省略（例如 3,135 音高密度测试曲在小手模型上约省略 4.7%）。
- **自然的演奏姿态与全链路物理防穿模。** 60 Hz 26-DOF 耦合求解器同步优化手腕与五指：手腕保持自然略低高度与手背微仰角，搭配不对称三轴二阶阻尼（落键沉腕缓冲充分、抬手与句末挑腕克制不反折）及轻柔连奏微脉冲；单音（SOLO）与和弦（CHORD）侧向约束与双向腕偏角走廊解耦，抑制单音偏手下戳并按骨骼实测跨度做比例化滚奏转枢；内置 8 套演奏/悬空多态穹顶手型与长短休止分级；集成 1 mm 琴键高度场、空闲指黑键 `12 mm` 净空、`1–2` 拇食指防拥挤、库仑静摩擦与 3D 同手/双手胶囊避让；手臂采用近肘虚拟转枢微摆与单源 C2 手肘角速度护栏（抑制大跳爆速折返），上身采用腰部优先的克制倾侧与琴凳平移（`torso.py`），肘部由躯干三维切片凸包防穿模（`elbows.py`）；曲首曲尾具备 `3.3–3.5 s` 单峰弧线与重力手指起/收手，自动贴合角色大腿曲面（`lap_contact.py`、`gravity_fingers.py`）；视线按**眼 → 头 → 手**提前跟随并抑制快速音型摇头，模型含眨眼形态键时支持常规与乐句慢眨眼（`eyes.py`）。
- **支持左手上跨右手（`L_over_R`）交叉手。** 默认开启（可用 `--no-crossing` 关闭），包含规划期交叉分配、平滑抬升弧、3D 双手胶囊避让与胸廓顺时针微转；暂未单独支持反向的右手跨左手（`R_over_L`）。
- **聚焦演奏肢体与乐句表达，不含面部表情与布料渲染。** 引擎会根据 MIDI 力度、密度、和弦占比与乐句自动分析 `MusicalIntent`，驱动手型变化、高潮幅度、呼吸起伏与慢眨眼，但不包含面部情绪表情系统；臂/肘/躯干、手指/琴键/邻指与休息手/大腿均做了物理碰撞防穿模，服饰、长发等次级物理与最终视频渲染需自行在 Blender 中配置。
- **支持多角色适配。** 参数通过环境变量完整开放骨架、手部标定、可达范围表、整体/手部缩放、座位坐标与场景对象名等覆盖项（无需改动源码，见下方说明）；主要在 Windows 上验证过。

## 仓库里有什么

只有算法。开发时用的角色、钢琴和场景模型涉及版权保护部分无法公开。模型适配算法对使用者来说有一定的难度，建议使用 AI 工具辅助您。

| 文件夹 / 模块 | 内容 |
|---|---|
| `pianist/planner/` | 指法规划：按同时起音的音组做束搜索，决定用哪只手、哪根手指、何时抬键、省略哪些音。含指蹼与别扭度定价、独立校验、听感保真度评估与试听音频合成 |
| `pianist/global_planning/` | 规划时用来筛选的手型规则（够得着的跨度、固定手掌时的转动范围、手腕移动） |
| `pianist/midi_input/` | MIDI 时钟、延音踏板（CC64；没有踏板的 MIDI 会按低音的变化补上，保留原谱踏板变化）、持音要求 |
| `pianist/performer/` | 核心动作管线：`pipeline.py` 为求解入口，`blender_main.py` 写入 Blender；默认调用 **`livelier_faster_rewrite/`**（第 3 代 26-DOF 耦合时空引擎，含 `coupled26` / `schedule` / `expression` / `biomechanics` / `intro_outro` 等），并保留 V1 引擎（`pose.py` / `motion.py` / `fast_settle.py`）；共享模块含 `nb_pool.py`（零 OpenMP 双层线程池）、`torso.py` / `torso_fast.py`（腰部优先躯干与肩部前送）、`elbows.py` / `elbows_fast.py`（近肘虚拟转枢微摆、躯干三维凸包避让与肘部平滑）、`lap_contact.py` / `gravity_fingers.py`（贴腿拟合与重力起收手）、`eyes.py`（眼-头-手提前跟随与眨眼）、`staging.py`（琴凳落脚与踏板驱动） |
| `pianist/lib/` | Blender 端的手臂、拇指和身体驱动，琴键几何，曲线写入 |
| `pianist/checks/` | `blend_audit.py`（在 Blender 内核对 `.blend` 琴键/踏板/残留动画与播放设置）与 `motion_quality_audit.py`（五维离线质检：手肘角速度变化率、触键精度、从容度、起收手与偏手按压检测） |
| `pianist/inputs/` | `build_piece.py`（从 MIDI 生成规划输入）、键盘布局和手指可达范围表 |
| `pianist/tests/` | 78 项自动化单测（生物力学约束、单音/和弦解耦与 C2 手肘速度护栏解析梯度 vs 有限差分、超跨滚奏转枢、多态手型与 `MusicalIntent`、五维离线质检回归、MIDI/踏板/边界条件及 V1/Blender 无 Numba 导入保护） |

## 依赖

- **Python**，装有 `numpy`、`scipy`、`mido`、`numba`。**`numba` 是硬性必需依赖**：核心求解器全部编译成机器码运行，未安装 `numba` 时程序会在启动阶段直接报错提示 `pip install numba`。第一次运行会先编译，结果缓存在磁盘上，改代码后才重新编译。
- **Blender**。它自带的 Python 只负责读写场景（无需在 Blender 内装 `numba`），求解在上面那个 Python 里进行。
- **试听音频**（输出里的 `preview.wav`；必需，缺少时求解会在最后生成音频这一步报错）：[FluidSynth](https://github.com/FluidSynth/fluidsynth/releases)（Windows 版解压到 `tools/fluidsynth/`）和 Dore Mark 的 Fazioli F308 SF2 音源（法齐奥里三角钢琴，soundfonts4u 制作；原站已关闭，可从 [Hugging Face 镜像](https://huggingface.co/datasets/projectlosangeles/soundfonts4u) 下载 `Dore Mark's Fazioli F308-v2.6.sf2`，放到 `tools/fazioli/`）。放在别处时用环境变量 `PIANOMOTION_FLUIDSYNTH`、`PIANOMOTION_SOUNDFONT` 指定。输出是 WAV，只做一次统一的音量调整。
- **测试环境**：主要在 Windows 11、Python 3.12、Blender 5.2 / 5.3 上验证。`report.json` 中的频段听感指标会自动调用系统自带的 General MIDI DLS 音色库（Windows `gm.dls` / macOS `gs_instruments.dls`），缺少时自动跳过该指标，不影响动作求解与 `preview.wav` 生成。

## 适配自己的角色须知

动作是针对具体模型求解的。MMD 模型作为一种常用的格式我在开发时进行了部分名称的映射适配，也支持通过配置和环境变量适配其他角色。使用前需要准备：

- **Blender 场景**，包含：
  - 一个使用 MMD（日文）骨骼名的骨架（如 `左手首`、`右ひじ`、`左親指０`、`上半身`、`右足首`），以及它驱动的网格。场景里只能有一个这样的骨架（如果包含头部/眼球骨骼与眨眼形态键，`rig_export.py` 会自动检测用于眼神与眨眼驱动）；请先在适配阶段保证世界坐标系满足 `+X` 低音→高音、`+Y` 演奏者→琴键、`+Z` 朝上（1 单位 = 1 米），将角色坐姿烘焙到 FK 腿骨、移除启用的腿部 IK 约束（`左足ＩＫ`/`右足ＩＫ` 等）与第三方 MMD 刚体外链约束（如 `mmd_bonetrack`）；蒙皮修改器需关闭双四元数保体积（`use_deform_preserve_volume=False`），指腹接触区域默认按约 `14 mm` 末节半径采样；
  - 88 个琴键对象，命名为 `key_21` … `key_108`（MIDI 音高）；
  - 琴凳对象 `bench_seat`（凳腿 `bench_leg*`）、琴键底板碰撞对象（默认 `piano_part_000`，可用 `PIANOMOTION_KEYBED` 覆盖）、钢琴的延音踏板对象（默认名写在 `performer/staging.py` 的 `PIANO_DAMPER`）、地板对象 `floor`（没有时地面高度按 0）。以上对象名均可通过环境变量覆盖，无需改源码。
- **`pianist/hand_calibration.json`**：每根手指的骨骼名、关节轴和方向、中性姿态、关节活动范围，以及指腹上的接触区域（`schema: all-digit-calibration`，由 `performer/kinematics.py`、`performer/rig_export.py` 和 `performer/blender_main.py` 读取，可用 `PIANOMOTION_HAND_CALIBRATION` 指定自定义文件）。仓库里没有生成它的工具，需要按自己的模型填写。
- **规划器键盘与可达范围表**：规划器默认直接读取导出 `rig.json` 内的键盘布局，并按 `rig_sha256` 自动采样缓存每指活动包络与触键半径表（无需再手工生成 `pad_rom_envelopes.json` / `pad_reach_conservative.json`；若需手工覆盖仍可使用 `PIANOMOTION_ENVELOPES` / `PIANOMOTION_RADII`）。
- **座位与缩放**：默认使用 `performer/rig_export.py` 中的 `DEFAULT_SEATING`、`CHARACTER_SCALE`、`HAND_SCALE`（见“开发时遇到的问题”），换角色时可直接用环境变量 `PIANOMOTION_SEAT`、`PIANOMOTION_CHARACTER_SCALE`、`PIANOMOTION_HAND_SCALE` 覆盖，无需改动源码（导出 rig 与烘焙 `.blend` 时需保持一致）。

然后运行：

```bash
cd pianist
# 1. 导出骨架、皮肤点、键盘，并自动生成带指纹的躯干碰撞轮廓 (<rig>.trunk.json)、腿面静置手位与眼部信息
blender -b your_scene.blend --python performer/rig_export.py -- --output performer/rig_cache/rig.json
# 2. （可选，默认首次求解会自动按 rig_sha256 采样缓存）手动预采样手指活动包络表
# python -m performer.hand_ranges
# 3. 从 MIDI 生成一首曲子的规划输入（多轨乐谱可用 --right/--left 指定左右手轨号）
python inputs/build_piece.py path/to/your_piece.mid your_piece
# 4. 规划 + 动作求解 + 写入 Blender
blender -b your_scene.blend --python-exit-code 1 --python performer/blender_main.py -- \
    --inputs inputs/your_piece --output ../output/your_piece
# 5. 核对写出的 .blend（可选）
blender -b ../output/your_piece/performer.blend --python checks/blend_audit.py -- ../output/your_piece
```

输出文件夹里有：

| 文件 | 内容 |
|---|---|
| `performer.blend` | 写好动画的场景，带试听音频，按音频同步播放 |
| `preview.wav` | 实际弹出来的声音：省略和提前抬起的音都按规划结果 |
| `plan.json` | 每个音的手、手指、抬键时间，以及省略了哪些音 |
| `report.json` | 省略和缩短的音数、各音区的缺失、动作/肘部/眼部统计、各阶段耗时 |
| `motion.npz` | 全部动画曲线（每秒 60 个采样） |
| `diagnostics.npz` | 逐帧指间间隙、重叠、双手间距等物理诊断曲线 |

### 常用命令行选项

| 写法 | 适用脚本 | 作用 |
|---|---|---|
| `--hand-engine {v2,v1}` | `blender_main.py` / `pipeline.py` | 切换动作求解引擎，默认 `v2`（耦合 26-DOF 时空引擎），`v1` 为旧版锚点求解 |
| `--hand-split {auto,soft,score}` | `blender_main.py` / `pipeline.py` | 分手模式，默认 `soft`（参考谱面分轨并允许优化跨手），`auto` 全自动分轨，`score` 严格锁定原轨 |
| `--no-crossing` | `pipeline.py` | 禁用 `L_over_R` 左手上跨右手交叉 |
| `--start S --end E` | `blender_main.py` / `pipeline.py` | 仅求解 `[S, E]` 秒区间（自动外扩 ±3.5 s 缓冲），适合快速切片试跑与调参 |
| `--plan-cache` / `--torso-cache` | `blender_main.py` / `pipeline.py` | 复用已有的 `plan.json` / `torso_elbows.npz`，跳过规划与躯干阶段秒级重算手部 |
| `--skip-solve` | `blender_main.py` | 不重新求解，用输出文件夹里已有的 `motion.npz` 重写 `.blend` |
| `--no-fidelity` | `blender_main.py` / `pipeline.py` | 跳过 STFT 频段听感评估（不影响动作求解与 `preview.wav`） |
| `--workers N` | `blender_main.py` / `pipeline.py` | 指定求解的并行线程/进程数（覆盖默认性能核线程数） |
| `--right T --left T` | `inputs/build_piece.py` | 指定 MIDI 中右手 / 左手轨道编号（不传时仅识别名为 `Right hand`/`Left hand` 的轨，其余交由算法分轨） |
| `--trunk-only` | `performer/rig_export.py` | 仅重导躯干防穿模轮廓 `<rig>.trunk.json`（改完服饰/躯干网格时用） |
| `--beam N` | `performer/pipeline.py` | 束搜索宽度，默认 `48` |
| `inputs/<曲名>/motion.json` | 曲目配置（仅 `--hand-engine v1`） | 旧版 V1 引擎的抬手高度倍数，如 `{"lift": 0.8}` |

### 环境变量（多角色适配与路径覆盖）

| 环境变量 | 作用 |
|---|---|
| `PIANOMOTION_PYTHON` | 求解用的 Python（必须装有 `numba`）。不设时用 `PATH` 上找到的 `python` |
| `PIANOMOTION_FLUIDSYNTH` / `PIANOMOTION_SOUNDFONT` / `PIANOMOTION_DLS` | 指定 `fluidsynth` 可执行文件、`.sf2` 钢琴音源与听感评估用 GM `.dls` 音色库路径 |
| `PIANOMOTION_RIG` | 用另一份导出的骨架，默认 `performer/rig_cache/rig.json` |
| `PIANOMOTION_HAND_CALIBRATION` | 指定自定义角色的手部标定 JSON，默认 `pianist/hand_calibration.json` |
| `PIANOMOTION_ENVELOPES` / `PIANOMOTION_ENVELOPES_OUT` | 指定规划器读取的包络表路径 / `hand_ranges` 的输出路径 |
| `PIANOMOTION_RADII` | 指定自定义角色的保守触键半径表 |
| `PIANOMOTION_CHARACTER_SCALE` / `PIANOMOTION_HAND_SCALE` | 覆盖角色整体缩放 / 手部缩放（导出 rig 与烘焙 `.blend` 时需保持一致） |
| `PIANOMOTION_SEAT` | 自定义座位偏移 `x,y,z`（米），默认沿用 `DEFAULT_SEATING` |
| `PIANOMOTION_BENCH` / `PIANOMOTION_BENCH_LEGS` | 覆盖琴凳面对象名（默认 `bench_seat`）与凳腿对象名列表（逗号分隔） |
| `PIANOMOTION_DAMPER` / `PIANOMOTION_FLOOR` / `PIANOMOTION_KEYBED` | 覆盖钢琴延音踏板对象名、地板对象名（默认 `floor`）与琴键底板对象名（默认 `piano_part_000`） |
| `PIANOMOTION_PEDAL_DEPTH` | 覆盖延音踏板下压行程（米）；默认目标 `0.020`（20 mm）并按踏板底面离地余量自适应限幅 |
| `PIANOMOTION_BODY_STYLE` / `PIANOMOTION_WAIST_FIRST` / `PIANOMOTION_CALM_STILL` | 躯干风格预设（`soloist` 默认 / `expressive` / `calm`）、腰部优先倾侧（默认 `1`）与克制静止模式（默认 `0`，设 `1` 进一步收窄摆幅） |
| `PIANOMOTION_LAP_CONTACT` / `PIANOMOTION_LAP_SLIDE_FOLLOW` | 开关曲首曲尾自动贴腿拟合（默认 `1`）及静置手跟随挪凳比例（默认 `0.91`） |

进程数默认取 CPU 大核的全部线程：Intel 大小核（P 核 / E 核）和 Arm big.LITTLE 只用性能核，所有核都相同时就用全部线程。进程会绑定到这些核上（Windows、Linux 读系统的核类型信息；macOS 只取性能核数量，不绑定）。

第一次运行时会为这个骨架计算双指可达/应变表（默认 V2 走进程内多线程 `livelier_faster_rewrite/reach_v2.py`，V1 走 `performer/reach_table.py`），约 20–30 秒，按 `rig_sha256` 与源码指纹缓存在 rig 旁或 `performer/rig_cache/`，骨架或求解代码变化时自动重算。

## 开发时遇到的问题

- **人太小**：开发用模型赤脚约 1.52 m，黑键八度差 3.4 mm 够不到。整个角色放大到 1.05 倍（约 1.60 m，`CHARACTER_SCALE`）。放大要以琴凳面中心为基点，否则人会整体升高，大腿顶进琴键底板。
- **手偏小**：放大后手腕到中指尖只有 15 cm（真人约 17 cm），白键八度会落在键的边上。两只手再单独放大到 1.12 倍（`HAND_SCALE`）。
- **手和人的缩放是独立的**：两个参数供调整直到合适观感（1.65 m 左右比例正常的模型只需通过环境变量将缩放设在 `1.0` 附近即可）。
- **手跨度建议至少八度，留些余量为宜**：真人手掌大概可跨 10 度，不少和弦也是跨八度弹的，将手适当放大可能会降低漏音的数量。
- **座位**：坐得太近、太高时，大腿会顶进琴键底板，手肘也弯得太紧。现在的 `DEFAULT_SEATING` 更靠后、更低。写入 Blender 时，琴凳面会降到坐着的身体下面，双脚落到地板上，右脚前掌踩在钢琴的延音踏板上（`performer/staging.py`）。

## 导出到 Unreal Engine 5.6（可选）

仓库提供完全独立的只读导出工具 [`pianist/ue56_export/`](pianist/ue56_export/README.md)，可将任意烘焙好的 `performer.blend` 导出为 **UE 5.6 Interchange** 厘米原生英文资产包（自动 60 fps 烘焙全部 MMD 约束与手部缩放、保留 Morph Targets、将 88 键+踏板+琴身合装为单骨骼 `SK_Piano`、桥接 MMD 材质为 PNG，并附带 UE 5.6 一键导入 + 自动组装 Level Sequence 脚本 `ue56_import.py` 与离线空场景回导自检）：

```bash
cd pianist
blender -b ../output/your_piece/performer.blend --python-exit-code 1 \
    --python ue56_export/export_to_ue56.py -- --output /path/to/UE_Exports/your_piece
```

详见 [`pianist/ue56_export/README.md`](pianist/ue56_export/README.md)（支持 `--mode skeletal|cache|both` 追加导出 Alembic `.abc` 保留布料/Geometry Nodes 形变）。

## 许可证

[AGPL-3.0](LICENSE)
