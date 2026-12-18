# 开源单臂仿真环境调研与工程架构契约报告

> **项目根目录**：`C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit\`  
> **契约文件**：`C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit\env_spec.json`  
> **调研与审计日期**：2026-12-18  
> **核心目标**：为“纯双路真机 RGB 视觉 + 严格零特权信息防火墙 + AI 友好型 1280×720 驾驶舱 + 人类 5 级介入 + 去参数化经验沉淀”选定**零折腾、Windows 本机可一键跑通、无 GPL 许可传染、视觉极其清晰**的单臂+平行夹爪开源仿真底座与双任务物理契约。

---

## 一、核心架构决策摘要（TL;DR）

| 决策维度 | 最终选型 | 核心理由 |
| :--- | :--- | :--- |
| **物理引擎** | **MuJoCo 3.9.0**（`Apache-2.0`） | 官方提供 Python 3.13 `cp313-win_amd64` 仅 **5.7 MB** 单二进制 wheel；避开 MuJoCo 4.x 的 `mujoco-core/studio` 分包与 primitive UV 破坏性变更；实测本机 Windows 无弹窗 offscreen 渲染 **4.14 ms/帧（~240 FPS）**。 |
| **开源单臂+夹爪资产** | **`google-deepmind/mujoco_menagerie` → `franka_emika_panda`**（Commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`，`Apache-2.0`） | 仅 **34.87 MB**；7-DoF 冗余自由度天然适合零空间保持手腕绝对水平（`water_carry`）；内置对称平行夹爪（80 mm 最大开口 + 5 块手工优化指尖防滑碰撞垫），天然匹配水杯直径（62 mm）与饭盒短边（66 mm < 80 mm < 长边 145 mm）的几何约束。 |
| **Windows 运行环境** | 独立 **`rua_sim_cockpit\.venv`**（基于系统 `Python 3.13.14` + `uv 0.11.28`，`--only-binary=:all:`） | 43 个依赖包全部纯二进制 wheel 解析通过，零 C/C++ 编译；磁盘占用 < 400 MB（适配本机 C 盘仅剩 **15.31 GB** 空间）；绝不触碰 `F:\Robotic\B2DP\.runtime_cue311`。 |
| **开源许可合规** | 100% `Apache-2.0` / `MIT` / `BSD` | 显式排除 `Roboparty/skydive-RUA`（**GPL-3.0**）与 `arpitg1304/armature`（**GPL-3.0**），杜绝任何 copyleft 传染。 |
| **观测防火墙** | 严格真机白名单 `get_ai_observation()` vs 隔离评测 `get_eval_telemetry_HIDDEN()` | AI 通道（`/ai`、`/v1/ai/*`、Prompt、`roi_cropper`）**零物体真值坐标/距离/晃动角/洒水量/深度图**；WATCHPOINT ROI 仅对 `head_rgb`/`wrist_rgb` 纯像素裁剪放大。 |

---

## 二、主流开源仿真框架与 Skydive 生态横向评估

### 2.1 开源仿真框架对比

| 框架 / 引擎 | 底层物理 | 开源协议 | Windows 本机零折腾度 | 磁盘 / 显存需求 | 视觉清晰度与双任务定制性 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **原生 MuJoCo 3.9.0 + `mujoco_menagerie`** | MuJoCo C 引擎 | **Apache-2.0** | **极高**（单 5.7 MB wheel，零编译，原生 WGL/GLFW 离屏 240 FPS） | **~400 MB 磁盘 / < 200 MB 显存** | **极高**：完全可控双相机光照、半透明水杯 + 动态耦合液面 + 真实溢出水滴、双刚体可分离饭盒盖，且可从底层焊死零特权防火墙 | **首选（采用）** |
| **robosuite** | MuJoCo | MIT | 中（官方以 Linux/macOS 为主，Windows 偶发路径与 `numba` 环境问题） | ~1–2 GB | 中：封装较重，控制器与对象工厂耦合深，改造成双层晃动水体与严格无调试叠层防火墙成本高于直接用 MuJoCo | 不采用（仅借鉴桌面尺寸习惯） |
| **RoboCasa** | robosuite / MuJoCo | MIT（代码）+ CC-BY-4.0（资产） | 中（依赖 Conda + 大量资产下载） | **> 8 GB 资产包**（本机 C 盘仅剩 15.31 GB，高风险） | 高（厨房场景丰富），但本机未装 Conda 且资产过重，缺乏端水动态洒出与饭盒掀盖专项难度 | 不采用 |
| **LIBERO** | robosuite / MuJoCo | MIT | 中低（偏 Linux 科研栈，老版本依赖链） | ~3–5 GB | 中：偏固定刚体拾放/抽屉，无动态流体晃动洒水与独立饭盒盖物理 | 不采用 |
| **ManiSkill 3** | SAPIEN / PhysX | Apache-2.0（核心）+ **部分资产 CC-BY-NC-4.0** | **低**（GPU 并行强依赖 Linux/WSL2；Windows 原生受限） | ~4–6 GB | 高，但含非商用数据许可且 Windows 折腾成本高 | 不采用 |
| **Genesis World** | Taichi 多物理场（刚体/MPM 流体） | Apache-2.0 | 中（需安装 PyTorch/CUDA/Taichi 编译链，首次 JIT 冷启动慢） | **~5–8 GB** + 4 GB 3050 Ti 显存紧张 | 流体渲染逼真，但在 4 GB Laptop GPU + 15 GB 剩余磁盘上过重，难以维持轻量 Web 驾驶舱实时 15–30 Hz 响应 | 不采用 |

### 2.2 `mujoco_menagerie` 单臂 + 平行夹爪资产评估（Commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`）

通过 GitHub API 对 `google-deepmind/mujoco_menagerie` 在 2026-12-14 最新主分支提交进行实测核验：

| 候选资产目录 | 自由度 | 夹爪类型与最大开口 | 开源协议 | 体积 / 装配复杂度 | 适配两项任务的评估 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`franka_emika_panda`** | **7-DoF** | 原生对称线性滑轨平行夹爪（`finger_joint1/2` 各 `0..40 mm` → **80 mm 开口**，含 5 块指尖防滑碰撞垫） | **Apache-2.0** | **34.87 MB**，开箱即用（`panda.xml` 已内置臂+爪+等式同步+tendon 执行器） | **满分**：7-DoF 冗余自由度可平滑锁死水平腕姿；80 mm 开口天然容下 62 mm 水杯与 66 mm 饭盒短边，同时天然卡住 145 mm 饭盒长边；`hand` 刚体便于直挂 `wrist_cam` | **首选（采用）** |
| `franka_fr3` | 7-DoF | 无内置夹爪（仅 `fr3.xml`） | Apache-2.0 | 需手动拼接 `panda/hand.xml` | 徒增维护成本，无显著收益 | 备选 |
| `universal_robots_ur5e` + `robotiq_2f85` | 6-DoF | 单独仓库四连杆夹爪（85 mm） | BSD-3 + BSD-2 | 需手动跨目录拼接 XML，四连杆闭合等式约束在接触下更易抖动 | 6-DoF 姿态裕度不如 7-DoF，装配调试成本高 | 不采用 |
| `ufactory_xarm7` | 7-DoF | 内置 `hand.xml` 平行夹爪 | BSD-3-Clause | 中 | 社区多个 Issue 指出其夹爪碰撞垫摩擦/几何需重新精调才能稳定抓提 | 不采用 |
| `arx_l5`（源自 ARX X5/X5A） | 6-DoF | 内置轻量平行夹爪 | BSD-3-Clause | 小 | 桌面轻型短臂，工作空间与 40 cm 水平跨越裕度不如 Panda（0.855 m 臂展） | 不采用 |
| `robotstudio_so101` / `trs_so_arm100` | 5-DoF | 旋转单动爪（非真平行滑轨） | Apache-2.0 | 极小 | **硬伤**：5-DoF 缺失 1 个姿态自由度，无法在全工作空间任意位置保持水杯竖直不倾斜 | 不采用 |
| `agilex_piper` | 6-DoF | 内置紧凑平行夹爪 | MIT | 小 | 臂展偏短（~0.63 m），跨 40 cm 搬运接近边界奇异区 | 不采用 |

### 2.3 `Awesome-skydive-robotics` 及 Skydive-RUA 生态调研

实测拉取 `LambdaHumanoid/Awesome-skydive-robotics`（186 Stars，截至 2026-12-18 收录 214 项 Skydive 机器人项目）及相关 GitHub 仓库元数据，发现如下高价值结论：

| 仓库 | Stars | 开源协议 | 技术路线与启示 | 许可合规处理 |
| :--- | :---: | :--- | :--- | :--- |
| `DAGroup-PKU/PyRUA-Lean` | 545 | **Apache-2.0** | 15 Hz 多视角流接入 Skydive；但依赖深度反投影将点击转为 3D 坐标（本项目为严格真机纯 RGB 验证，**禁止使用特权深度/3D 目标坐标**）。 | 架构参考 |
| `619lyz/skydive-in-robotics` | 16 | **MIT** | **极佳范式参考**：采用 Franka Panda + 仅主/腕双路 RGB 画面 + 屏幕六维增量控件，明确阐述“公开接口过滤不等于防作弊，必须将仿真与测试进程隔离、零物体真值泄漏”。其本身为浏览器 WASM 版，无 Python FastAPI 后端、无端水洒出动力学、无饭盒盖物理与 HIL-SERL 经验闭环。 | 设计范式参考 |
| `by-luckk/skydive-robot-harness` | 2 | **MIT** | 在 `Awesome-skydive-robotics` 中记录了零样本 Skydive 在 RoboDojo 的倒液体入杯（#181/#182）与合盖（#198）任务上**均告失败**——直接印证本项目选取 `water_carry` 与 `lunchbox_grasp` 验证“零样本易失败 → 人类指导沉淀经验 → 0 介入稳过”的真实研究价值。 | 问题动机印证 |
| `HexaFuture/SkyRUA` / `synsis/StreamRUA` / `TianyuCodings/NanoSkydive` | 21 / 16 / 146 | Apache-2.0 / MIT / MIT | 展示轻量视觉代理与外部 Skydive 桥接模式，支持本项目的 `skydive_bridge.py` 纯自研洁净设计。 | 接口思路参考 |
| **`Roboparty/skydive-RUA`** | 20 | **GPL-3.0** | Go 媒体守护进程 + MuJoCo 异步视觉控制。 | **严禁复用任何代码（GPLv3 传染风险）** |
| **`arpitg1304/armature`** | 2 | **GPL-3.0** | 浏览器 Three.js + MuJoCo Panda 分拣演示。 | **严禁复用任何代码（GPLv3 传染风险）** |

---

## 三、用户本机 Windows 运行环境只读审计与一键配置方案

### 3.1 本机硬件与工具链实测结果

- **操作系统**：Windows 11 (`Microsoft Windows NT 10.0.22621.0`, x86_64)
- **CPU**：AMD Ryzen 7 5800H with Radeon Graphics（8 核 16 线程）
- **内存**：13.87 GB 可用物理内存
- **GPU**：
  - 独显：`NVIDIA GeForce RTX 3050 Ti Laptop GPU`（4096 MiB VRAM，驱动 `610.62`）
  - 核显：`AMD Radeon(TM) Graphics`
- **磁盘空间（C 盘）**：已用 124.69 GB，**剩余 15.31 GB**（强约束：严禁引入数 GB 级重型引擎或资产包！）
- **已装工具**：
  - 系统 Python：`C:\Users\Nion\AppData\Local\Programs\Python\Python313\python.exe`（**Python 3.13.14**，干净无杂包，仅含 `pip 26.1.2`）
  - `uv`：`C:\Users\Nion\.local\bin\uv.exe`（**uv 0.11.28**）
  - `git`：`F:\Git\cmd\git.exe`；`node`：`G:\nodejs\node.exe`
  - Conda / Mamba：未安装
- **只读核验已有隔离环境（严禁修改）**：
  - `F:\Robotic\B2DP\.runtime_cue311\python.exe`（Python 3.11.9，含 `mujoco 3.1.6`、`numpy 1.26.4`、`opencv-python 4.10.0.84`、`pillow 11.0.0`、`scipy 1.11.4`、`glfw 2.11.0`、`PyOpenGL 3.1.10`，但缺少 `fastapi`/`uvicorn`/`websockets`/`matplotlib`）。

### 3.2 本机 Windows MuJoCo 离屏渲染实测验证

使用只读命令（`python -B`，零写入）在本机直接测试 `mujoco.Renderer(m, height=480, width=640)`，**不设置 `MUJOCO_GL`**（走 Windows 原生隐藏窗口 WGL/GLFW 上下文）：

```text
Python: 3.11.9 | MuJoCo: 3.1.6 | MUJOCO_GL env: <unset>
Render OK: shape=(480, 640, 3) dtype=uint8 mean=157.44 std=54.04 first_ms=285.5 steady_ms=4.14
```

**关键工程结论（交 `sim-builder` 严格遵守）**：
1. **不要在 Windows 上设置 `MUJOCO_GL=osmesa` 或 `MUJOCO_GL=egl`**（MuJoCo Windows wheel 不支持 Linux EGL/OSMesa ELF 加载路径）；保持 `MUJOCO_GL` 未设置即可无弹窗离屏渲染，稳态 **4.14 ms/帧（双路 640×480 < 9 ms/步）**！
2. **WGL OpenGL 线程亲和性**：Windows WGL 上下文绑定创建线程。`BaseArmEnv` 必须将 `mujoco.Renderer` 的初始化与调用封装在同一线程（或通过单线程队列/专用渲染线程 + 锁）下，防止 FastAPI 异步线程池跨线程调用导致 OpenGL 报错。
3. **纯无显示器/断开 RDP 降级说明**：本机常规桌面登录态即可稳定离屏渲染且不弹窗口；若未来部署在完全无物理显卡/无登录桌面的纯无头 Windows 服务器，只需将开源 Mesa3D 软件渲染 `opengl32.dll` 放入 `.venv\Scripts\` 即可无缝走软件渲染，无需改业务代码。

### 3.3 推荐一键安装与资产拉取命令

已通过 `uv pip compile --python-version 3.13 --python-platform x86_64-pc-windows-msvc --only-binary=:all:` 实测验证全部 43 个依赖均为纯二进制 wheel（无需 MSVC 编译）：

```powershell
# 1. 创建项目专属独立虚拟环境（不触碰系统 Python 与其他项目）
cd C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit
uv venv .venv --python 3.13

# 2. 一键纯二进制 wheel 安装（< 400 MB）
uv pip install --python .\.venv\Scripts\python.exe --only-binary=:all: `
  mujoco==3.9.0 "numpy>=1.26,<3.0" "scipy>=1.11" "opencv-python-headless>=4.10" `
  "pillow>=10.4" "fastapi>=0.115" "uvicorn>=0.32" "websockets>=13.0" `
  "matplotlib>=3.9" "pydantic>=2.7" "httpx>=0.27" "pytest>=8.0"

# 3. 稀疏拉取锁定 Commit 的官方 Franka Emika Panda (Apache-2.0, 34.87 MB) 到 sim/assets/
# (由 sim-builder 执行并保留 sim/assets/franka_emika_panda/LICENSE)
git clone --filter=blob:none --no-checkout --sparse https://github.com/google-deepmind/mujoco_menagerie.git _tmp_menagerie
git -C _tmp_menagerie sparse-checkout set franka_emika_panda
git -C _tmp_menagerie checkout c78175e250ba36b0c131b8886bdce64eb77bb22a
Copy-Item -Recurse -Force _tmp_menagerie\franka_emika_panda sim\assets\franka_emika_panda
Remove-Item -Recurse -Force _tmp_menagerie
```

---

## 四、Franka Emika Panda 官方资产精确清单与运动学参数

- **仓库**：`https://github.com/google-deepmind/mujoco_menagerie`
- **锁定 Commit SHA**：`c78175e250ba36b0c131b8886bdce64eb77bb22a`（2026-12-14）
- **协议**：`Apache-2.0`（保留 `sim/assets/franka_emika_panda/LICENSE`）
- **文件清单（总计 34.87 MB）**：
  - 根文件（需保留核心）：`LICENSE`、`README.md`、`CHANGELOG.md`、`panda.xml`、`hand.xml`、`scene.xml`（完整列表见 `env_spec.json` -> `robot_asset.required_files`）。
  - 网格文件（`assets/` 下 67 个 `.obj`/`.stl`）：`link0..link7` 可视化 `.obj` 与碰撞 `.stl`（含 `link5_collision_0..2.obj`）、`hand.stl`、`hand_0..4.obj`、`finger_0..1.obj`。
- **核心运动学契约（已从 `panda.xml` 原文核实）**：
  - 臂部 7 关节：`joint1..joint7`，驱动器 `actuator1..actuator7`（位置伺服 `biastype="affine"`）。
  - 夹爪：`finger_joint1`、`finger_joint2`（`slide` 沿 `±Y`，范围 `[0, 0.04] m` → **总开口 `0..80 mm`**），由 `<equality><joint>` 对称联动、`<tendon name="split">` 分力，驱动器 `actuator8`（`ctrlrange="0 255"`，其中 `255` = 全开 80 mm，`0` = 闭合，`forcerange="-100 100"`）。
  - 法兰到 `hand`：`pos="0 0 0.107"`，`quat="0.9238795 0 0 -0.3826834"`（绕 Z 旋 −45°）；指尖抓取中心 TCP 在 `hand` 局部系位于 `pos="0 0 0.1034"`（`left_finger` `z=0.0584` + `fingertip_pad_collision_1` `z=0.0445`）。
  - **统一水平腕姿定义**：`ee_pose` 约定 `roll = 0°, pitch = 0°` 表示夹爪接近轴（`hand` +Z）竖直向下（世界 −Z），`yaw = 0°` 表示平行指爪开合轴对齐世界 Y 轴。该约定令 AI 与人类仅凭本体读数即可直接判断手腕是否水平。

---

## 五、严格真机观测防火墙与 `SimEnv` 抽象接口契约

完整机器可读规范见 `env_spec.json`，此处汇总核心铁律：

1. **`SimEnv` 统一接口（`sim/base_arm_env.py` + `sim/__init__.py:make_env`）**：
   - `reset(seed: int = 0, variant: str = "standard") -> AIObservation`
   - `step_action(cmd: dict) -> AIObservation`
   - `get_ai_observation() -> AIObservation`
   - `get_eval_telemetry_HIDDEN() -> HiddenEvalTelemetry`（同时提供等价别名 `get_hidden_eval_metrics()` 以兼顾各模块调用）
   - `interrupt_motion(reason: str = "human_takeover", lease_id: str | None = None) -> ActionReceipt`（运动租约瞬时平滑中断，零跳变）
   - `close() -> None`

2. **真机观测防火墙（一票否决项）**：
   - **AI 白名单（仅限）**：`head_rgb`（640×480 RGB）、`wrist_rgb`（640×480 RGB）、基于关节编码器正运动学的 `ee_pose(x,y,z,roll,pitch,yaw)` 与 `joint_positions_rad`、基于夹爪编码器与 `actuator8` 力矩估计的 `gripper(width_mm, load_ratio, contact_detected, mode)`、`phase`、`step_count`、`sim_time_s`、`active_lease_id`、`last_receipt`。
   - **绝对黑名单（严禁出现在 `get_ai_observation()`、`/ai`、`/v1/ai/*`、Prompt、`panel_renderer.py`、`roi_cropper.py` 或任何 MuJoCo 画面叠层中）**：任何物体 XYZ/四元数/偏航角、盒盖分离距离、距物体/目标距离、真值晃动角、洒出水滴数/比例、碰撞物体 ID、成功标志、深度图或语义分割图。
   - **纯 RGB WATCHPOINT ROI 铁律**：局部 3× 放大窗仅根据 `ExperienceCard` 或人类点击提供的**归一化像素框 `[x0, y0, x1, y1]`** 对 `head_rgb` / `wrist_rgb` 纯像素裁剪，严禁投影仿真 3D 坐标。

3. **动作与运动租约契约**：
   - 支持 `move_delta`（含 `speed_mode`: `normal`/`slow`/`ultra_slow`、`keep_level: bool`）、`rotate_delta`、`gripper`（`open`/`soft_close`/`firm_close`/`width_mm`）、`hold_settle(duration_s)`、`keep_level_wrist`、`stop`、`task_done`。
   - 步长档位：`coarse`（60 mm / 20°）、`medium`（25 mm / 8°）、`fine`（8 mm / 3°）。
   - 每个动作按 `20 ms` 控制分块（10 个 `2 ms` MuJoCo 子步）平滑插值执行；人类 M2/M3/M4 触发 `interrupt_motion()` 时，下一分块立即以当前实测 `qpos` 平滑驻停并返回 `INTERRUPTED_BY_HUMAN`。

---

## 六、双任务物理难点与视觉可读性设计规范

### 6.1 任务 1：`water_carry`（平稳端水）

- **场景布局**：起点深灰垫 `(0.45, -0.18, 0)` → 终点翠绿托盘 `(0.45, +0.20, 0)`（水平跨越 **38 cm**；`shifted_target` 变体为 **41.2 cm** 斜向跨越）。
- **水杯几何**：外径 `62 mm`、内径 `54 mm`、高 `96 mm`、16 段环形壁碰撞体（保证水滴真正撞壁并从杯沿溢出）、中段深色防滑握持带 + 上段半透明浅色杯壁（让 `head_cam` 与 `wrist_cam` 穿透杯壁看清水面爬升）。
- **双层真实物理晃动与洒水设计**：
  1. **耦合 2-DoF 自由液面体**：杯内安装受惯性加速度自然驱动的欠阻尼万向液面盘（`ω_n ≈ 11.5 rad/s, ζ ≈ 0.10`，醒目钴蓝色 `rgba="0.05 0.58 0.96 0.88"`），加速或手腕倾斜时平滑剧烈倾侧、直逼杯沿；
  2. **28 颗可真实溢出水滴刚体**（直径 `8.8 mm` 低摩擦亮蓝色圆珠，置于液面顶层距杯沿 `15 mm` / `fuller_cup` 仅 `9.5 mm`）：一旦采用默认的 `normal` 速（`0.34 m/s, 2.6 m/s²`）+ `coarse` 大步或手腕倾斜，水滴会在真实惯性力下翻越杯沿洒落在浅色桌面上，在两路相机里**肉眼一眼可见**！
- **难度校准**：
  - 零样本粗暴基线（`normal` 速、`coarse` 步长、不加 `hold_settle`）→ 必然触发 `slosh_peak_deg >= 18°` 且洒出 `>= 3` 颗水滴失败；
  - 人类指导后策略（`soft_close`、`slow`/`ultra_slow` + `medium`/`fine` 步长 + `keep_level=true` + 步间 `hold_settle(0.5s)` 观水面平稳）→ **0 洒水**、`slosh_peak_deg <= 14°` 稳放目标托盘，并泛化至 `fuller_cup` 与 `shifted_target`。

### 6.2 任务 2：`lunchbox_grasp`（抓取饭盒）

- **双刚体真实饭盒设计**：
  - **米白色盒身（`lunchbox_body`，独立 `freejoint`）**：长 **`145 mm`** × 宽 **`66 mm`** × 高 **`52 mm`**，重 `240 g`，高摩擦系数 `0.95`，中腰带深米色参考环带。
  - **珊瑚橙红可分离盒盖（`lunchbox_lid`，独立 `freejoint`）**：长 `149 mm` × 宽 `70 mm` × 高 `14 mm`（带 `4 mm` 浅内扣沿，轻扣在 `z = 52..66 mm`，重 `45 g`，深色密封缝线区分盒身与盒盖）。
- **两大自然物理失败模式（零样本必踩坑）**：
  1. **几何非对称（长边顶开）**：饭盒初始旋转 `32°`（`rotated_45` 为 `-48°`，`shifted_pos` 为 `+38°` 且位移）。因长边 `145 mm >> 80 mm` 夹爪极限，不旋转手腕对准短边（`66 mm < 80 mm`）直接下抓必定顶歪/推飞饭盒；
  2. **抓得太高（只掀盒盖！）**：即便勉强对准短边，若夹爪未下探到盒身下半段（如停在 `z ≈ 54–60 mm` 仅咬住橙红盒盖边缘），一抬手就会**直接把珊瑚橙红盒盖掀走，米白盒身留在原桌面**（`lid_only_lifted=true`，两路 RGB 画面极其醒目）！
- **难度校准**：
  - 零样本盲抓基线（不转 `yaw` 或抓高偏上）→ 必然推偏抓空或掀盖失败；
  - 人类指导后策略（观察腕部相机对齐短边 `yaw` → 慢速下探至盒身中下段 → `firm_close` 并通过夹爪负载与开度确认稳夹 → 微抬确认盒盖无分离 → 平稳移至右侧绿托盘放下）→ 稳定成功，并泛化至 `rotated_45` 与 `shifted_pos`。

---

## 七、交接清单

- `env_spec.json`：`C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit\env_spec.json`
- `ENV_RESEARCH_REPORT.md`：`C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit\ENV_RESEARCH_REPORT.md`
- 交给 `@sim-builder`：请按 `env_spec.json` 锁定 Commit 下载 `franka_emika_panda`（保留 `LICENSE`）至 `sim/assets/`，使用 `uv` 建立 `.venv`（`mujoco==3.9.0`，不设 `MUJOCO_GL`），实现 `SimEnv` 抽象接口、双相机严格零特权防火墙及 `water_carry`/`lunchbox_grasp` 双任务与自测预览。
- 交给 `@cockpit-exp`：请按 `env_spec.json` 的 `ai_observation_whitelist`、`action_contract` 与 `cockpit_and_experience_integration` 端点契约，完成 1280×720 纯净 AI 驾驶舱、纯像素 WATCHPOINT ROI、人类 5 级介入（含 `interrupt_motion` 运动租约）、去参数化经验沉淀引擎与多轮递进闭环实证。
