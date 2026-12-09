# dynamimic_ode_mjlab

基于内置 `ThirdParty/mjlab`（MuJoCo-Warp）构建的 **DynaMimic + ODE Policy** 人形机器人全身动作跟踪训练与部署框架。

## 相对 SuperMimic 的核心改进

1. **物理先验可微世界模型（DynaMimic）**
   - 将原版 SuperMimic 隐式预测下一帧状态增量的世界模型，升级为 **DynaMimic 物理先验动力学世界模型**（`--wm_type dynamimic`，同时保留 `--wm_type supermimic` 便于消融对比）。
   - 网络以航向不变状态、动作、域随机化参数与各候选支撑连杆的运动学特征为输入，预测 4 × 5 ms 子步接触力旋量 $W_t \in \mathbb{R}^{4 \times |\mathcal{C}| \times 6}$ 及广义残差力 $\tau_{\text{res}, t}$。
   - **结构化物理约束层**：显式保证单边法向力 $F_z \ge 0$、摩擦锥 $\|F_{xy}\|_2 \le \mu F_z$ 及与法向力成比例的连杆力矩界，并保持 $SE(2)$ 航向等变性。
   - **纯 PyTorch 可微拉格朗日刚体前向动力学**（`src/dynamimic/dynamics.py`）：直接从编译后的 MuJoCo `MjModel` 解析质量、惯量、转子等效惯量（`armature`）、PD 增益与力矩限幅，通过 CRBA 质量矩阵 $M$、RNEA 偏置项 $h$ 与 2 × 10 ms 半隐式欧拉积分（隐式处理阻尼与未饱和 PD 速度项）显式求得下一帧基座与关节的位置和速度。
   - **仿真接触力旋量监督与镜像增强**：在 `TrackingSim` 中通过 `ContactSensor(reduce="netforce")` 记录各候选支撑连杆相对连杆原点的世界系接触力与力矩，联合状态轨迹损失、归一化力旋量损失 $\mathcal{L}_{\text{wrench}}$ 与残差正则 $\mathcal{L}_{\text{res}}$ 端到端训练，并支持矢状面左右镜像增强（同步镜像极矢量力与轴矢量力矩）。

2. **ODE 动作动力学策略头（ODE Policy）**
   - 默认采用 ODE 动作动力学输出头（`--action_head ode`，保留 `--action_head ref_skip` 作为对照）：
     $$\Delta a_t = \operatorname{clip}\!\big(\text{dec}(z_t, o_{t-9:t}),\, -\delta,\, \delta\big), \qquad a_t = \operatorname{clip}(a_{t-1} + \Delta a_t,\, a_{\min},\, a_{\max})$$
   - 相比直接输出目标关节位置或固定参考跳连，动作增量积分天然抑制高频抖动，显著降低动作加速度与真机电机冲击。

3. **价值梯度一致性（Value-Gradient Consistency）**
   - 启用 `--v_gcons 0.5`，复用 32 步 SHAC BPTT 反向传播得到的中间状态梯度监督 Critic 的状态梯度 $\nabla_S V(S)$，结合 $SO(3)$ 切空间对齐与中心差分特征雅可比，提升长视界想象回传的终端价值引导精度。

4. **参考编码器与跟踪奖励增强**
   - **参考编码器**：除标准 MLP 编码器外，支持动力学条件交叉注意力编码器（`--ref_enc xattn`），用因果历史观测 Transformer 查询未来参考帧序列。
   - **窄核跟踪与精细接触奖励**：采用窄核跟踪奖励（`--std_scale 0.35`）、手腕高精度核（`--wrist_kernel 0.5`）及自适应脚部接触防滑奖励（`--contact_reward 0.25`）。
   - **更强 Sim-to-Real 域随机化**：在摩擦系数、躯干质心偏移、关节编码器零偏之外，新增手腕随机负载质量（`--wrist_payload 2.0`）与随机命令延迟（`--act_lag 1,4`，单位 5 ms 子步），并在刚体前向动力学中显式建模质心偏移与手腕负载。

5. **训练稳定性与系统级加速**
   - **策略与重置配方**：集成自模仿学习（`--sil 1.0`）、策略 EMA（`--pi_ema 0.995`）、基于动作特征聚类的多样性均衡采样（`--div_k 24`）与失败前驱回退重置（`--fail_reset 0.3`）。
   - **优化器与护栏**：采用可捕获的 `MuonAdam`（`wd = 0.1`）+ `FlatAdam`、WSD 学习率调度（预热 → 平台期 → 余弦退火）以及异常损失跳步护栏（`--wm_guard` / `--v_guard` / `--v_clip`）。
   - **显存与吞吐优化**：对 32 步刚体 BPTT 启用激活重计算（大幅降低峰值显存占用，适配 16 GB 单卡训练），配合归一化 `float16` 接触力回放池、`torch.compile` 与全链路 CUDA Graph 捕获（仿真采样、世界模型更新、策略/Critic 更新）。

## Conda 环境配置

```bash
# 创建新 conda 环境（自动以 editable 模式安装 ./ThirdParty/mjlab 和当前包）
conda env create -f environment.yml
conda activate dynamimic_mjlab

# 或在已有兼容的 conda 环境中直接安装 editable 包：
pip install --no-build-isolation --no-deps -e ./ThirdParty/mjlab -e .
```

> `scripts/train.py`、`scripts/play.py`、`tools/export_onnx.py` 和 `src/dynamimic/__init__.py` 均已自动将 `./ThirdParty/mjlab/src` 置于 `sys.path` 首位，无需额外配置 `PYTHONPATH`。

## 使用方式

```bash
# 1. 训练（默认使用 DynaMimic 物理先验世界模型 + ODE 策略头，加载 assets/g1 与 assets/motions/lafan1_g1）
python scripts/train.py --robot g1 --log_dir logs/g1_dynamimic --seed 0

# 指定自定义动作目录 / 交叉注意力编码器 / 显存友好配置
python scripts/train.py --robot g1 --motion_dir /path/to/motions --log_dir logs/g1_xattn --ref_enc xattn --pi_batch 1024

# 消融对比：切换回原版 SuperMimic 隐式世界模型或 ref_skip 策略头
python scripts/train.py --robot g1 --log_dir logs/g1_supermimic --wm_type supermimic --action_head ref_skip

# 2. 交互式播放（MuJoCo Viewer + 参考刚体标记点）
python scripts/play.py --ckpt logs/g1_dynamimic/ckpt_012000.pt --clip_idx 0 --loop

# 3. 批量 GPU 无头评估（测试默认 LAFAN1 或指定目录下全部动作）
python scripts/play.py --ckpt logs/g1_dynamimic/ckpt_012000.pt --eval --out logs/g1_dynamimic/eval.json

# 4. 导出部署 ONNX + YAML
python tools/export_onnx.py logs/g1_dynamimic/ckpt_012000.pt deploy/g1.onnx
```

## 目录结构

```text
dynamimic_ode_mjlab/
├── ThirdParty/mjlab/         # 内置 mjlab 源码（MuJoCo-Warp 仿真引擎）
├── assets/
│   ├── g1/                   # 独立 Unitree G1 (29-DoF) 配置、g1.xml 与全部 35 个 mesh 文件
│   │   ├── g1_constants.py
│   │   └── xmls/
│   └── motions/
│       └── lafan1_g1/        # G1 对应的 LAFAN1 动作 CSV 数据
├── docs/                     # 参考论文（DynaMimic / ODE Policy）
├── environment.yml           # Conda 环境配置 (dynamimic_mjlab)
├── pyproject.toml            # Python 包配置 (dynamimic)
├── scripts/
│   ├── train.py              # 训练入口
│   └── play.py               # 交互播放 & 批量评估入口
├── tools/
│   └── export_onnx.py        # ONNX + YAML 导出与数值一致性校验
└── src/dynamimic/            # 核心算法与训练框架
    ├── __init__.py           # 绑定 assets/ 与 ThirdParty/mjlab，导出 DynaMimicRunner / TrainCfg
    ├── runner.py             # TrainCfg 与 DynaMimicRunner（训练、评估、CUDA Graph、v_gcons）
    ├── dynamics.py           # MJCF/MjModel 解析的纯 PyTorch 可微拉格朗日刚体前向动力学（CRBA + RNEA）
    ├── networks.py           # DynaMimicWorldModel、WorldModel（基线）、ODE/ref_skip Policy、Critic
    ├── optim.py              # 可捕获 MuonAdam 与 FlatAdam
    ├── objective.py          # SHAC 想象目标函数
    ├── buffer.py             # GPU 端指针回放池（含归一化 fp16 接触力旋量）
    ├── env.py                # 基于 ThirdParty/mjlab 的无同步 TrackingSim 与接触力旋量采集
    ├── mdp.py                # 观测、窄核与接触奖励、软/硬终止与特权 Critic 特征
    ├── motion.py             # 50 Hz 动作库、多样性聚类与自适应脚部接触检测
    ├── dr.py & mirror.py     # 域随机化与左右镜像增强（含接触力旋量镜像）
    ├── kinematics.py         # MJCF 解析的 PyTorch 可微前向运动学
    ├── rotations.py          # 逐元素可编译 SO(3)/四元数/6D 工具
    └── robot.py              # RobotSpec 定义与 assets/<robot> 加载器
```
