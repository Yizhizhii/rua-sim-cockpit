# 人类介入实操图文指南（macOS + Skydive 双窗口配合）

在 macOS 启动服务后，推荐开**两个浏览器窗口**：
- **窗口 A（给 Skydive 看和操作）**：`http://127.0.0.1:8765/ai`（纯净 `1280×720` AI 驾驶舱，严格零特权信息）
- **窗口 B（你自己操作）**：`http://127.0.0.1:8765/mentor`（左侧同步看到完整 AI 驾驶舱，右侧多出 **`HUMAN MENTOR CONSOLE (M0–M4)`** 导师抽屉）

> [!TIP]
> 在 `/mentor` 页面里，**左侧就是实时同步的 AI 画面**，所以你只需要盯着 `/mentor` 窗口，一边看 Skydive 在左侧试错，一边用右侧抽屉随时点拨或接管；Skydive 那边盯着 `/ai` 窗口完全看不到你的导师面板。

---

## 一、认识 `/mentor` 人类导师控制台（实拍全景）

![/mentor 人类导师控制台全景图](./images/mentor_console_live.png)

右侧 **`HUMAN MENTOR CONSOLE (M0–M4)`** 从上到下分为 6 个功能区，对应你的全部介入操作：

| 面板区域 | 你能做什么 | 典型使用时机 |
|---|---|---|
| **1. Intervention Level (`M0–M4`)** | 一键切换 `M0 Observe` / `M1 Hint` / `M2 Takeover` / `M3 Teleop` / `M4 E-Stop`，下方实时显示当前控制权归属（`Lease Owner: ai` 或 `human_m2`） | 快速确认当前谁在控臂 |
| **2. M1 Language Guidance** | 输入中文/英文**定性视觉-动作指导**；点 **`Inject M1 Hint`** 实时注入 Skydive 上下文（不中断运动），或点 **`Inject & Compile Card`** 直接尝试编译沉淀 | Skydive 方向偏了或策略不对，先“开口点拨”看它能否自己改过来 |
| **3. M2 Takeover / M3 Teleop / M4 E-Stop** | **`M2 Takeover Cockpit`**：`~29 ms` 无锁抢占当前动作租约，直接用左侧动作按钮/键盘替它走几步；<br>**`M3 Keyboard Teleop`**：连续键盘微调遥操；<br>**`Release + Compile Card`**：交还控制权给 Skydive，并自动把刚才的介入切片编译成经验卡片 + 解锁 L-C 闭环原语；<br>**`M4 E-STOP` / `+ Rollback`**：危急时刻一键刹停（或回退到安全状态），处理完点 **`Clear E-Stop`** 恢复 | 发现水快洒出来、夹爪只夹到盒盖、或 Skydive 卡在死循环时立刻接管示范 |
| **4. Task & Watchpoint ROI Controls** | 切换任务（`water_carry` / `lunchbox_grasp`）、改 `variant`/`seed` 并 `Reset`；也可一键切 **`ROI: Cup Rim`** / **`ROI: Fingers`**，或**直接用鼠标点击左侧 `HEAD`/`WRIST` 相机画面**，把中间的绿色纯 RGB `WATCHPOINT ROI` 放大窗移到你想让 Skydive 盯紧的位置 | 教 Skydive“盯哪儿看”（杯口水面 / 夹爪指尖接触处） |
| **5. Experience DAG & HIL-SERL Dual Buffer** | 实时查看已沉淀的 `ExperienceCard` 卡片、命中次数、重复介入次数，以及 `D_demo`（仅人类介入双写）vs `D_RL`（全部步数）计数 | 确认刚才教的经验是否真正入库并生效 |
| **6. Intervention History** | 查看历史每次介入记录及是否通过结果门控（`VERIFIED`） | 复盘哪些指导生效、哪些被拦截 |

---

## 二、实战演练 1：平稳端水（`water_carry`）如何从洒水教到 0 介入

````carousel
![第 1 步（R1 冷启动翻车）：看到水面剧烈倾斜与洒水，准备介入](./images/cockpit_water_r1_fail.png)
### 第 1 步：观察冷启动表现（`M0 Observe`）
- 初始 `REFERENCE ALERT` 显示 **`COLD START (0 CARDS)`**，右侧 L-C 宏全为 `LOCKED`。
- Skydive 默认保持 **`Coarse`（粗步长）+ `Normal`（常速）** 直接横移。
- 你在左侧 **`WRIST CAMERA`** 看到蓝色水面剧烈倾斜、在 **`HEAD CAMERA`** 看到蓝色水滴洒到桌面——这就是最佳介入时机。
<!-- slide -->
![第 2 步（R2 人类介入）：M2 接管 + M1 语言提示 + 示范小步慢移](./images/cockpit_water_r2_takeover.png)
### 第 2 步：一键接管 + 教它盯哪儿看 + 示范动作（`M1 + M2`）
1. 在 `/mentor` 右侧第 3 区点 **`M2 Takeover Cockpit`**（若水快倾覆直接点 **`M4 E-STOP`** 再 `Clear E-Stop`）：
   - 顶栏立刻变橙色 **`HUMAN_TAKEOVER`**，底部 `RECEIPT` 显示 `INTERRUPTED_BY_HUMAN`，Skydive 的下一条动作会被自动拦截（HTTP `409`）。
2. **设定视觉焦点**：点第 4 区 **`ROI: Cup Rim`**（或直接用鼠标点 `WRIST CAMERA` 里的杯口位置），让中间 `WATCHPOINT ROI` 死盯杯口水面。
3. **写 M1 定性指导**：在第 2 区文本框输入：
   > `端水时保持手腕水平、切换细步长与慢速移动，见液面倾斜爬壁先停顿回稳再继续`
   点 **`Inject M1 Hint`**（此时左侧 `REFERENCE ALERT` 底部立刻亮起橙色 **`M1 HINT:`** 横幅）。
4. **亲自示范几步**：在 `/mentor` 左侧动作区点 **`Fine (3)`** + **`Ultra-Slow`**，按 `A/D/W/S/Q/E`（或点按钮）平稳水平移动并偶尔按 `Space`（`Wait/Obs`）等水面平静，安全放到绿色目标垫上（此期间每一步都会自动双写进 `D_demo` + `D_RL`）。
5. **收尾沉淀**：点击第 3 区 **`Release + Compile Card`**，交还控制权并触发经验编译！
<!-- slide -->
![第 3 步（R3 沉淀生效）：自动挂载对比前兆帧与原则，解锁 F1 宏，0 介入稳达](./images/cockpit_water_r3_success.png)
### 第 3 步：验证沉淀生效 → 0 介入完成（R3 & 新变体 R4）
- 点 `Reset` 开启下一轮（或者在 `variant` 填入 `fuller_cup` / `shifted_target` 测试未见变体）：
  - `REFERENCE ALERT` 自动挂出后台从刚才介入片段抠出的 **`[NORMAL | PRECURSOR]` 纯 RGB 对比小图 + 差异热图 + 精炼定性原则**；
  - 右侧 **`L-C CLOSED-LOOP MACROS`** 自动点亮解锁 **`Level Slow Carry (F1)`**；
  - 此时保持 **`M0 Observe`** 放手让 Skydive 自己跑，它就能按原则切慢速/调 `F1`、边看 ROI 水面边稳稳送到绿垫，实现 **0 介入、0 洒水**！
````

---

## 三、实战演练 2：抓取饭盒（`lunchbox_grasp`）如何纠正“掀盒盖 / 夹长边”

````carousel
![第 1 步（R1 冷启动翻车）：只夹住盒盖上沿导致掀盖](./images/cockpit_lunchbox_r1_fail.png)
### 第 1 步：识别两种典型翻车（`M0 Observe`）
- 饭盒长边比夹爪最大开口宽，且顶部珊瑚红盒盖是独立可分离刚体。
- 冷启动时 Skydive 常常要么**不转手腕直接下抓顶歪长边**，要么**下探不够只夹住盒盖上沿**——如上图 `HEAD CAMERA` 所示，提起来后**只有红色盒盖被掀走，米白盒身还留在桌上**。
<!-- slide -->
![第 2 步（R2 人类介入）：M2 接管 + 对齐短边 + 放低夹盒身下半段](./images/cockpit_lunchbox_r2_takeover.png)
### 第 2 步：接管示范“转腕对窄边 + 低位稳夹”（`M1 + M2`）
1. 点 **`M2 Takeover Cockpit`** 接管控制权（顶栏变 **`HUMAN_TAKEOVER`**）。
2. 点第 4 区 **`ROI: Fingers`**（或点击 `WRIST CAMERA` 饭盒边缘），让 ROI 放大窗盯紧夹爪指尖与盒身接触处。
3. 在第 2 区输入 M1 指导并点 **`Inject M1 Hint`**：
   > `抓饭盒先旋转手腕使夹爪跨向窄边，放低夹爪至盒盖接缝下方的盒身下半段居中稳夹，微抬确认不掀盖再搬运`
4. 切 **`Fine (3)` + `Slow`** 亲自示范：
   - 按 **`Shift+Q` / `Shift+E`**（Yaw 旋转）把夹爪两指对齐饭盒**短边两侧**；
   - 按 **`E`（-Z Down）** 放低到盒身下半段（别停在红盖上）；
   - 按 **`F`（Firm-Close）** 稳夹，按 **`Q`（+Z Up）** 微抬确认盒身与盒盖一起平稳离桌，再横移至绿色托盘按 **`O`（Open）** 放下。
5. 点 **`Release + Compile Card`** 完成经验卡片编译与原语解锁。
<!-- slide -->
![第 3 步（R3 沉淀生效）：挂出掀盖前兆对比帧，解锁 F3 宏，0 介入送达](./images/cockpit_lunchbox_r3_success.png)
### 第 3 步：验证沉淀生效 → 0 介入完成与变体泛化
- 下一轮重置（可把 `variant` 改为 `rotated_45` 或 `shifted_pos` 测大角度旋转泛化）：
  - `REFERENCE ALERT` 自动展示 `[正常低位跨窄边 | 仅掀盒盖前兆]` 对比图与精炼定性原则；
  - 右侧自动解锁 **`Narrow Low Grasp (F3)`**；
  - 放手 `M0 Observe`，Skydive 即可 0 介入完成旋转对齐、低位稳夹与完整搬运！
````

---

## 四、操作中必须牢记的 3 条“避坑法则”

> [!IMPORTANT]
> 1. **写 M1 语言指导时，严禁写物体级硬阈值数字！**
>    - ❌ 错误写法：`把握力控制在 <=38%`、`对准 66mm 短边`、`下探到 z=0.04m`、`晃动别超 15°`。这些会被后台 **`ExperienceLinter`** 直接拦截拒绝入库。
>    - ✅ 正确写法：**“盯哪里看 + 什么视觉前兆叫快出事 + 相对怎么调”**（例如：`注意看杯口液面，见液面倾斜爬壁立刻停顿并切慢速小步`、`先转腕对准较窄一侧，再下探至盒盖下方盒身处稳夹`）。
> 2. **一定要点 `Release + Compile Card`（而不是只点 `Release to AI`）来沉淀！**
>    - 如果你只是临时救场、这次操作自己也没救好，点 **`Release to AI`**（不编译卡片，防止坏样本污染经验库）；
>    - 当你成功把机器人从失误中救回并稳稳化解风险后，点 **`Release + Compile Card`**，系统会校验结果门控、自动从刚才介入前后抠出 `256×256` 纯 RGB `[NORMAL | PRECURSOR]` 对比帧，并写入 `graph.sqlite` 与 `D_demo`。
> 3. **随时用鼠标点相机图就能改 Watchpoint ROI**
>    - 只要在 `/mentor` 里点击 `HEAD CAMERA` 或 `WRIST CAMERA` 任意位置，中间绿框 `WATCHPOINT ROI` 就会立刻以该像素为中心做纯 RGB 局部放大，Skydive 在 `/ai` 里也会同步看到放大后的特写。

---

## 五、常用键盘速查（M2 接管 / M3 遥操时直接按）

| 快捷键 | 功能 | 快捷键 | 功能 |
|---|---|---|---|
| `W` / `S` | 前移 `+X` / 后移 `-X` | `Shift+W` / `Shift+S` | 腕部 `Pitch +/-` |
| `A` / `D` | 左移 `+Y` / 右移 `-Y` | `Shift+A` / `Shift+D` | 腕部 `Roll +/-` |
| `Q` / `E` | 上抬 `+Z` / 下探 `-Z` | `Shift+Q` / `Shift+E` | 腕部 `Yaw +/-`（对准饭盒窄边） |
| `1` / `2` / `3` | 步长：`Coarse` / `Medium` / `Fine` | `O` / `G` / `F` | 夹爪：`Open` / `Soft-Close` / `Firm-Close` |
| `Space` | `Wait & Observe`（停顿稳水面） | `Enter` / `Esc` | `Task Done` / `Cancel` |
| `F1` – `F4` | 触发已解锁的 L-C 闭环原语宏 | — | — |
