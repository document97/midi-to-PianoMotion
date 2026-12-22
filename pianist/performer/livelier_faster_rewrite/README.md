# `livelier_faster_rewrite`：耦合 26-DOF 时空钢琴手部运动引擎

`livelier_faster_rewrite`（`--hand-engine v2`，报告标识 `coupled_spacetime`）是 `performer` 的新一代纯 CPU 手部/手臂求解引擎，以**分层连续时空非线性最小二乘**取代 V1 的锚点拼接与独立手指 IK。

- **纯 CPU、`float64`、零 OpenMP**：全部 `@njit(cache=True, nogil=True)` 核统一由无死锁双层线程池 [`nb_pool.py`](../nb_pool.py) 调度。
- **26-DOF 腕-指联合优化**：单手 6 腕 + 20 指在同一块带状（`bw = 78`，含 D1+D2+D3）Gauss-Newton/LM 系统中联合求导，保留精确交叉 Hessian $H[w, q]$。
- **单源生物力学与防穿模**：30 Hz 热启动、60 Hz 耦合求解与线搜索共享同一套编译态残差/解析导数与悬停接触核，集成 3D 胶囊碰撞、1 mm 双线性高度场与库仑静摩擦。
- **切片与缓存**：支持 `[--start, --end]`（自动外扩 ±3.5 s）及 `--plan-cache` / `--torso-cache` 复用。

---

## 六阶段管线

```mermaid
flowchart TD
    A["Stage 1: reach_v2 + planner.parallel / --plan-cache"] --> B["Stage 2: 30 Hz 热启动<br/>geometry + note_prep/schedule/expression + spacetime_core + intro_outro"]
    B --> C["Stage 3: Torso(calm_still) + elbows(decoupled_smooth)<br/>或 --torso-cache"]
    C --> D["Stage 4a: 60 Hz 26-DOF 全耦合<br/>单次并发 sched60 + Red-Black 并行窗 + R->L->R 胶囊 ALM"]
    D --> E["Stage 4b: 闭环协同<br/>重算 Torso/Elbows -> 60 Hz Polish -> 重力起/收手 -> 终版 Elbows"]
    E --> F["Stage 5: bake_fast + 前臂扭转零误差平滑 + eyes"]
    F --> G["Stage 6: motion/diagnostics/torso_elbows/plan/report + 异步 preview.wav"]
```

1. **Stage 1（规划）**：`reach_v2` 在 14-DOF 下求解双指可达/应变表并按 `rig_sha256 + 源码哈希` 缓存；`plan_parallel` 支持分轨、`L_over_R` 交叉、停泊手占位衰减与同键防乒乓；`DamperClock` 钳制止音释放。
2. **Stage 2（三层编排与 30 Hz 热启动）**：`V2HandGeometry` 测量指腹/指蹼并打包 1 mm 高度场与动态白键窄颈区；`note_prep`（阻尼键深/自动滚奏/B 样条）→ `schedule`（统一白键宏 Y 走廊 + `±0.55 s` 乐句 Y 窗、触键/抛物线/C2 渐入释键回弹、休止分级与跨手门控让位）→ `expression`（基于 `MusicalIntent` 的多态手型与呼吸叠加）；R/L 并发单遍 30 Hz Schur-ALM，并由 `intro_outro` 生成约 `3.3–3.5 s` 单峰缓速起/收手弧线。
3. **Stage 3（躯干与肘部）**：`Torso(calm_still=False)`（可通过 `PIANOMOTION_CALM_STILL=1` 开启克制模式）+ `elbows(decoupled_smooth=True)`（或复用 `--torso-cache`）。
4. **Stage 4（60 Hz 全耦合与闭环）**：并发构建一次 `sched60` 跨全部 5 轮复用；12 s 滑窗（`win=720, hop=540`）走 **Red-Black 两趟并行**（先并发偶数窗，再对偶数邻窗 C2 过渡锚定并并发奇数窗），窗内 `single_thread=True` 带状 Cholesky LM + 1-to-1 标量代价单调回溯线搜索 + 逐帧收敛守卫；完成 R→L→R 双向胶囊交互与躯干刷新后做 Body-Sync Polish，最后拼接 `gravity_fingers` 重力起/收手并跑终版肘部平滑。
5. **Stage 5–6（烘焙、视线与导出）**：`bake_fast` 并行臂 IK / 指旋转 / 实达键深钳制 / 单调键面回弹 / 胶囊质检；`arm.smooth_forearm_twist_sequence` 零掌位误差低通前臂扭转；`eyes.solve` 零相位限速生成**眼 → 头 → 手**提前跟随与眨眼；异步渲染 `preview.wav` 并落盘全部产物。

---

## 核心生物力学与物理约束

参数集中维护于 [`config.py`](config.py)，编译态残差与导数位于 [`biomechanics.py`](biomechanics.py)：

| 类别 | 机制要点 |
|---|---|
| **指弓与多态手型** | 强 PIP 拱形 + 灵活 MCP 主击键铰链（主动 PIP 独立、按底键床柔顺卸载）；8 套演奏/悬空原型（`SHAPE_CURVED`/`ELONGATED`/`CARESS`/`VAULTED`/`IDLE_CASCADE`/`IDLE_OPEN`/`IDLE_VAULTED`/`DRAPED_AIR`）+ 2 套休止分级原型（`SHAPE_IDLE_REST_SHORT`/`LONG`）；空闲 MCP 微抬保黑键净空；C2 平滑护墙防折叠与过伸 |
| **解剖耦合、单音/和弦解耦与拇食指净空** | 双态 PIP–DIP 协同（`0.68`，悬空锁紧、触键柔顺）；MCP 侧副韧带屈曲-展收耦合（弯曲 >26° 最多收窄 28%）；基于 `rig.web` 的指蹼限位与扇面均衡，强化 `1–2` 拇食指防拥挤（`LATERAL_BOUNDS[1]` 尺侧收紧至 `10°`、`WEB_MIN_SPREAD_DEG[0]=26.5°`、`WEB_PINCH_K=24.0`）；单音（`chord_t=0`）与和弦（`chord_t=1`）解耦侧摆墙与指蹼上限，横向松弛门控为 `wf_t * chord_t` 防止高斯平展外泄到单音；双层 MCP+PIP 腱间联合（JT） |
| **腕臂走廊、近肘摆动与手肘角速度护栏** | 自然略低手腕高度（`PLAY_PAD_CLEARANCE_M=14.0 mm`、`PLAY_PITCH_NOMINAL_DEG=14.0°`）；三轴二阶阻尼弹簧手腕（`ω_n=13.5, ζ=0.74`）与 60 Hz 最小急动度平滑（`W_WD2[2]=7.6, W_WD3[2]=0.115`）；单音外翻上限 `14.8°`（和弦平滑展宽至 `19.5°`）；30/60 Hz 同步单音/和弦双级 C2 尺/桡偏护墙（单音 `-8.5°..+10.5°` / 应急 `-14.5°..+16.5°`，和弦放宽至 `-10.5°..+12.0°`）；近肘虚圆心比例跟随（`ELBOW_FOLLOW=0.13`）+ 两级 C2 臂长护墙（`0.935 / 0.965 * (l1 + l2)`）+ 单源解析 C2 手肘角速度护栏（`>370 deg/s` 启动，常规演奏零代价）；拇指 CMC 耦合旋前（`±7.5°`） |
| **接触、Y 轴平稳与静摩擦** | Boltzmann 平滑支撑指腹（`tau = 1.2–1.5 mm`）；`eval_idle_hover_contact` 对进入黑键区空闲指自动抬升 `12 mm` 黑键净空；统一白键宏 Y 基线 + `±0.55 s` 乐句 Y 包络 + 白键宽舒适悬停 Y 带 + 动态窄颈区；库仑静摩擦触键锁 X、随深度渐进锁 Y |
| **3D 碰撞、躯干眼神与起/收手** | 1 mm 高度场水平排斥 + 耦合 Hessian 内同手（`1.2 mm`）/双手（`13 mm` 皮肤净空）胶囊避让 + `L_over_R` 平滑抬升弧；腰部优先躯干倾侧（`torso.py`/`torso_fast.py`）与防摇头眼-头-手提前跟随（`eyes.py`）；长休止（≥1.2 s）停外侧并抬高 `30 mm` 微曲收拢，短休止（0.40–1.2 s）真实侵入时门控侧移，早段 `OPENING_NO_LAP_SECONDS = 10.0` 内不落腿；起/收手为 `3.3–3.5 s` 单峰弧线 + PCHIP 弧长重定时 + 全指 3D 净空迭代 + `gravity_fingers` C1 键床前立面窗 ODE |

---

## 模块地图

| 模块 | 职责 |
|---|---|
| [`__init__.py`](__init__.py) / [`config.py`](config.py) / [`packs.py`](packs.py) | Numba 跨模块 `.nbc/.nbi` 缓存失效保护；唯一配置中心；10 个 `NamedTuple` 参数包（保 `@njit` ≤24 参数） |
| [`biomechanics.py`](biomechanics.py) / [`geometry.py`](geometry.py) / [`kernels.py`](kernels.py) | 单源生物力学能量与解析导数；Rig 几何/LBS 拆分/1 mm 高度场/窄颈区；零分配 FK、Boltzmann 指腹、单源 `eval_idle_hover_contact`、高度场与 4×4 Cholesky |
| [`reach_v2.py`](reach_v2.py) / [`note_prep.py`](note_prep.py) / [`schedule.py`](schedule.py) / [`expression.py`](expression.py) | 14-DOF 可达表缓存；Schedule 三层拆分（键深/滚奏/B 样条 → 触键/抛物线/空闲手与休止分级 → 多态手型与 `MusicalIntent` 表达叠加） |
| [`spacetime_core.py`](spacetime_core.py) / [`coupled26_eval.py`](coupled26_eval.py) / [`coupled26.py`](coupled26.py) | 30 Hz Schur-ALM 与 60 Hz 分发；26-DOF 帧残差/Jacobian/Hessian 与 1-to-1 标量代价；`bw=78` 下带状 Cholesky LM 与 Red-Black 并行滑窗 |
| [`intro_outro.py`](intro_outro.py) / [`bake_fast.py`](bake_fast.py) / [`driver.py`](driver.py) | `3.3–3.5 s` 单峰起/收手、弧长重定时、起手肩部可达域护栏与 3D 净空检验；Stage 5 并行烘焙；6 阶段总控 `run_v2()` |
| 共享模块：[`nb_pool.py`](../nb_pool.py)、[`gravity_fingers.py`](../gravity_fingers.py)、[`eyes.py`](../eyes.py)、[`reach_flick.py`](../reach_flick.py)、[`torso_fast.py`](../torso_fast.py) | 双层无死锁线程池；起/收手 3D 重力 ODE（C1 键床前立面窗）；零相位眼-头-手提前跟随（`LOOKAHEAD_S=0.48 s`、`HEAD_YAW_LAG_S=60 ms`）与固定音型抑制；外侧轻挑；躯干 Numba 核 |

---

## 切片调参工作流

在 `pianist` 目录下执行；算法参数统一收敛于 `config.py`，支持 `PIANOMOTION_RIG` / `PIANOMOTION_LAP_*` / `PIANOMOTION_BODY_STYLE` 等通用环境变量：

```powershell
# 全曲跑过一次后，复用 plan.json 与 torso_elbows.npz 秒级重算 45s..65s 片段
python -m performer.pipeline --inputs inputs/your_piece --output ../output/your_piece_slice `
  --start 45 --end 65 --plan-cache ../output/your_piece/plan.json `
  --torso-cache ../output/your_piece/torso_elbows.npz --no-fidelity

blender -b your_scene.blend --python-exit-code 1 `
  --python performer/blender_main.py -- --output ../output/your_piece_slice --skip-solve --no-native-check
```

---

## 架构与维护准则

- **单一真理源**：参数统一收敛在 `config.py`；30 Hz / 60 Hz / 线搜索共用 `biomechanics.py` 与 `kernels.py` 单源核。
- **职责单一**：按清晰职责拆分小模块（`note_prep`/`schedule`/`expression`/`intro_outro`），所有改进均通过通用生物力学与优化机制实现，不做单曲特判。
- **自动锁死的底层护栏（78 项单测）**：纯 CPU `float64`、零 OpenMP `prange`/`parallel=True`、`@njit` ≤24 参数、V1/Blender 无 `numba` 洁净导入、26-DOF 解析梯度（含单音/和弦解耦、C2 手肘角速度护栏、大腕偏角与双手胶囊碰撞）vs 中心有限差分一致，以及长指比例跨度/滚奏转枢、空闲手/黑键净空/腰部躯干/眼头跟随/Y 轴/规划器/踏板与边界条件回归（配合 [`../../checks/motion_quality_audit.py`](../../checks/motion_quality_audit.py) 五维离线质检）。
- **缓存与文档同步**：新增公共编译模块须纳入 `__init__.py` 缓存失效监控（改外部内联常量时手动清 `livelier_faster_rewrite/__pycache__/*.nb*`）；架构变更同步更新本文档与 `tests/`。

---

## 测试与表现快照

单元测试位于 [`../../tests/`](../../tests/)（[`test_biomechanics.py`](../../tests/test_biomechanics.py)、[`test_kernels_and_pool.py`](../../tests/test_kernels_and_pool.py)、[`test_musical_intent.py`](../../tests/test_musical_intent.py)、[`test_parity_solvers.py`](../../tests/test_parity_solvers.py)、[`test_v1_and_imports.py`](../../tests/test_v1_and_imports.py)、[`test_audit_regressions.py`](../../tests/test_audit_regressions.py)，共 **78 项**）：

```powershell
$env:PIANOMOTION_TEST_RIG = "<绝对路径>/rig.json"
python -m pytest tests -v
```

基于 Ryzen 7 8845H（8C/16T）在小手测试模型（`1.05/1.12`）实测：

| 指标 | 高密度快曲（244 s / 2,987 音） | 宽和弦抒情曲（330 s / 2,245 音） |
|---|---|---|
| 全程求解耗时（含规划 / `coupled26`） | **151.6 s**（含重算 `pair_table` 21 s）/ **42.1 s** | **99.1 s** / **24.3 s** |
| 触键误差 p50 / p95 (mm) | L **0.07 / 7.91** · R **0.17 / 10.47** | L **0.00 / 7.44** · R **0.01 / 2.54** |
| 穿键 >3 mm / `overlap` / `lap` / `forearms` | L **1283** · R **679** / **0 · 0 · 0** | L **1489** · R **359** / **0 · 0 · 0** |
| 演奏态手腕高度 `z p50` / 俯仰 `pit p50` | L **+32.0 mm / 14.9°** · R **+30.2 mm / 14.1°** | L **+35.7 mm / 13.1°** · R **+35.7 mm / 13.1°** |
| 拇食指（1–2）最小 / p05 指腹间距 | L **12.6 / 23.3 mm** · R **15.4 / 26.6 mm** | L **7.1 / 25.7 mm** · R **11.1 / 26.1 mm** |
| Blender `native_check`（`blend_audit` 0 问题） | **0.00158 mm**（125 帧） | **0.00146 mm**（168 帧） |
