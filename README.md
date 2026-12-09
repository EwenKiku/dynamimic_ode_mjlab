# supermimic_mjlab

精简优化版 SuperMimic / PartyMimic 全身人形动作跟踪框架，直接使用本仓库内置的 `ThirdParty/mjlab`。

## 核心特性

- **纯全关节参考接口**：彻底移除 `sparse5` 关键点接口、`kp2q`、`kp_aux`、`obs_err` 与地形（`terrain` / `terrain_infer`）及冗余分配器代码。
- **固定参考动作跳连**：策略输出始终为
  $$a_t = \frac{q_{\text{ref}}(f+1) - q_0}{\alpha} + \text{dec}(z_t, o_{t-9:t})$$
- **启用价值梯度一致性（`--v_gcons 0.5`）**：复用 BPTT 反向传播的中间状态梯度监督 $\nabla_S V(S)$，结合 $SO(3)$ 切空间对齐与中心差分特征雅可比。
- **核心提效与稳定配方**：半隐式结构化世界模型（`DRIFT_W = 0.625`）+ 50% 左右镜像增强、`MuonAdam`（`wd = 0.1`）+ `FlatAdam`、32 步想象 SHAC BPTT + 自模仿（`--sil 1.0`）+ 策略 EMA（`--pi_ema 0.995`）、窄核奖励（`--std_scale 0.35`）+ 手腕核/负载 + 脚部接触防滑 + 随机命令延迟（`--act_lag 1,4`）、多样性聚类与失败前驱回退重置、长训护栏以及全链路 CUDA Graph 捕获。

## Conda 环境配置

```bash
# 创建新 conda 环境（自动以 editable 模式安装 ./ThirdParty/mjlab 和当前包）
conda env create -f environment.yml
conda activate supermimic_mjlab

# 或在已有兼容的 conda 环境中直接安装 editable 包：
pip install --no-build-isolation --no-deps -e ./ThirdParty/mjlab -e .
```

> `scripts/train.py`、`scripts/play.py`、`tools/export_onnx.py` 和 `supermimic/__init__.py` 均已自动将 `./ThirdParty/mjlab/src` 置于 `sys.path` 首位，无需额外配置 `PYTHONPATH`。

## 使用方式

```bash
# 1. 训练（默认直接加载 assets/g1 与 assets/motions/lafan1_g1）
python scripts/train.py --robot g1 --log_dir logs/g1_lafan --seed 0

# 指定自定义动作目录 / 交叉注意力编码器
python scripts/train.py --robot g1 --motion_dir /path/to/motions --log_dir logs/g1_xattn --ref_enc xattn --pi_batch 1024

# 2. 交互式播放（MuJoCo Viewer + 参考刚体蓝色标记点）
python scripts/play.py --ckpt logs/g1_lafan/ckpt_012000.pt --clip_idx 0 --loop

# 3. 批量 GPU 无头评估（测试默认 LAFAN1 或指定目录下全部动作）
python scripts/play.py --ckpt logs/g1_lafan/ckpt_012000.pt --eval --out logs/g1_lafan/eval.json

# 4. 导出部署 ONNX + YAML
python tools/export_onnx.py logs/g1_lafan/ckpt_012000.pt deploy/g1.onnx
```

## 目录结构

```text
supermimic_mjlab/
├── ThirdParty/mjlab/         # 内置 mjlab 源码（仅用于仿真引擎，不再加载其机器人资产）
├── assets/
│   ├── g1/                   # 独立 G1 机器人配置、g1.xml 与全部 35 个 mesh 文件
│   │   ├── g1_constants.py
│   │   └── xmls/
│   └── motions/
│       └── lafan1_g1/        # G1 对应的 40 条 LAFAN1 动作 CSV 数据
├── environment.yml           # Conda 环境配置
├── pyproject.toml            # Python 包配置 (supermimic)
├── scripts/
│   ├── train.py              # 训练入口
│   └── play.py               # 交互播放 & 批量评估入口
├── tools/
│   └── export_onnx.py        # 关节接口 ONNX + YAML 导出与一致性检查
└── src/supermimic/           # 算法、接口与 Runner 模块
    ├── __init__.py           # 优先绑定 assets/ 与 ThirdParty/mjlab，导出 SuperMimicRunner / TrainCfg
    ├── runner.py             # TrainCfg 与 SuperMimicRunner（训练、评估、CUDA Graph、v_gcons）
    ├── networks.py           # 半隐式 WorldModel、参考跳连 Policy（MLP / XAttn）、Critic
    ├── optim.py              # 可捕获 MuonAdam 与 FlatAdam
    ├── objective.py          # SHAC 想象目标函数
    ├── buffer.py             # GPU 端指针回放池
    ├── env.py                # 基于 ThirdParty/mjlab 的无同步 TrackingSim
    ├── mdp.py                # 观测、窄核奖励、软/硬终止与特权 Critic 特征
    ├── motion.py             # 50 Hz 关节动作库、多样性聚类与自适应脚部接触
    ├── dr.py & mirror.py     # 域随机化与左右镜像增强
    ├── kinematics.py         # MJCF 解析的 PyTorch 可微前向运动学
    ├── rotations.py          # 逐元素可编译 SO(3)/四元数/6D 工具
    └── robot.py              # RobotSpec 定义与 assets/<robot> 加载器
```
