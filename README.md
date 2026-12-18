# moco-aug：多目标组合优化的神经求解器与高效实例增强

本仓库是本科大创项目“面向多目标组合优化问题的抽象化方法研究”的重写版本。旧代码保留在 git 历史中（提交 `21c5171` 及之前），本版本从零实现。

研究问题：主流神经多目标求解器（PMOCO、WE、POCCO 等）在推理时枚举全部 8^M 种坐标对称变换做实例增强（双目标 TSP 8 次，三目标 512 次）。能否只用少量挑选出的变换，拿到接近全量增强的帕累托前沿质量，从而大幅降低求解时间？

## 当前进度（阶段 E0：评测与复现框架）

- `moco/problems`：标准多目标 TSP（M 个目标，每个目标一组二维坐标）与双目标 0-1 背包（容量 50→12.5，100/200→25）
- `moco/models/policy.py`：POMO 注意力编码器-解码器，偏好向量嵌入后加到节点嵌入和解码查询上（WE-Add 思路）
- `moco/train.py`：POMO 多起点 + 共享基线 REINFORCE，加权和（`ws`）或 Tchebycheff（`tch`）标量化
- `moco/rollout.py`：偏好扫描求解；`moco/augment`：8^M 坐标变换，可传入任意子集
- `moco/pareto.py`：非支配筛选、精确超体积（HV），按 PMOCO/WE 的参考点和理想点归一化（`moco/benchmarks.py`）
- `baselines/ws_local_search.py`：加权和 + 2-opt（TSP）/ 贪心（背包），用于检查 HV 计算是否合理

## 安装

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# RTX 5060 等 50 系显卡需要 PyTorch 2.7+ 且为 CUDA 12.8 及以上的构建：
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q
```

## 训练

```bash
python -m moco.train --config experiments/configs/tsp2_n20.yaml
# 任意覆盖配置：
python -m moco.train --config experiments/configs/tsp2_n20.yaml --set epochs=50 batch_size=32
# 断点续训：
python -m moco.train --config experiments/configs/tsp2_n20.yaml --resume runs/tsp2_n20/last.pt
```

配置沿用文献设置：200 轮 × 每轮 10 万实例，Adam 学习率 1e-4，加权和。为适配 8 GB 显存，n=100 的批大小降为 32，n=200 降为 16。GPU 上默认开启 bf16 自动混合精度（`amp: true`）。

## 评测

```bash
python -m moco.evaluate --ckpt runs/tsp2_n20/last.pt --n-instances 200            # 不增强
python -m moco.evaluate --ckpt runs/tsp2_n20/last.pt --n-instances 200 --aug all  # 全量 8^M 增强
python -m baselines.ws_local_search --problem tsp --n-obj 2 --n 20 --n-instances 200
```

评测默认用固定随机种子生成 200 个测试实例；`--data` 可加载文献公开的测试集（形状 `(B, n, F)` 的 `.pt` 文件）。双目标用 101 个均匀权重，三目标用 105 个（单纯形格点，13 等分）。

## 计划

E0 复现 → E1 增强代价曲线 → E2 增强挑选策略 → E3 四目标 → E4 目标置换对称 → E5 套用到已发表模型。详见项目规划文档。
