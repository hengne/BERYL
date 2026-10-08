# PyTorch 安装与使用说明

本项目已为 **Apple Silicon (M3 Max)** 设备安装并验证 PyTorch 2.14.0。本文档记录安装信息、环境要求、基本用法以及常见问题，便于随时查阅。

---

## 1. 环境信息

| 项目 | 版本 / 详情 |
|------|------|
| 操作系统 | macOS (Darwin 25.6.0, arm64) |
| Python | 3.11.10 (miniconda base) |
| PyTorch | **2.14.0** |
| torchvision | 0.29.0 |
| torchaudio | 2.11.0 |
| GPU 加速后端 | **MPS** (Metal Performance Shaders) |
| MPS 可用 | ✅ True |

> 注意：本系统没有 NVIDIA GPU，因此 **不支持 CUDA**。所有 GPU 加速均通过 Apple Silicon 的 MPS 后端实现。

---

## 2. 验证安装

打开终端，运行以下命令确认安装成功：

```bash
python3 -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

预期输出：

```
2.14.0 True
```

如果 `True` 出现，说明 PyTorch 已就绪并能调用 M3 Max 的 GPU。

---

## 3. 基本用法

### 3.1 创建设备对象

```python
import torch

# 优先使用 MPS（Apple Silicon GPU），不可用时回退到 CPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)
```

### 3.2 张量在 GPU / CPU 之间移动

```python
# CPU 张量
x_cpu = torch.randn(3, 3)

# 搬到 GPU
x_gpu = x_cpu.to(device)

# 搬回 CPU（如果需要和 numpy / PIL 等库互操作）
x_back = x_gpu.to("cpu")
```

### 3.3 模型在 GPU 上训练

```python
import torch.nn as nn

model = nn.Linear(10, 2).to(device)   # 模型搬到 MPS
x = torch.randn(64, 10, device=device)  # 数据也搬到 MPS
y = model(x)
```

### 3.4 MPS 同步（计时或调试时常用）

MPS 操作是异步的，做性能基准测试时需要显式同步：

```python
torch.mps.synchronize()    # 类似 CUDA 的 torch.cuda.synchronize()
```

### 3.5 常用模块一览

```python
import torch
import torch.nn as nn                # 神经网络层
import torch.nn.functional as F      # 函数式 API（relu、softmax 等）
import torch.optim as optim          # 优化器（SGD、Adam 等）
from torch.utils.data import Dataset, DataLoader   # 数据加载
import torchvision                   # 计算机视觉工具
import torchaudio                    # 音频处理
```

---

## 4. 训练一个最小例子（MNIST）

下面是一个端到端最小示例，验证整个 PyTorch + MPS 流程可以跑通：

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 数据
transform = transforms.Compose([transforms.ToTensor()])
train_data = datasets.MNIST("./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# 模型
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# 训练 1 个 epoch
model.train()
for batch_idx, (x, y) in enumerate(train_loader):
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    pred = model(x)
    loss = loss_fn(pred, y)
    loss.backward()
    optimizer.step()
    if batch_idx % 200 == 0:
        print(f"batch {batch_idx:4d}  loss={loss.item():.4f}")
```

---

## 5. MPS 已知限制

虽然 MPS 在大多数常见算子上与 CUDA 行为一致，但仍有少量操作不被支持。遇到 `NotImplementedError` 时，按下面顺序处理：

1. **回退到 CPU**：对单个张量 `.to("cpu")` 后再运算，最后再搬回 `mps`。
2. **升级 PyTorch**：MPS 支持矩阵持续扩张，新版本可能已覆盖。
3. **查看官方状态**：<https://pytorch.org/docs/stable/notes/mps.html>

常见受限操作：
- 复杂的 `torch.scatter` / `torch.gather` 模式
- 部分 `torch.linalg` 高级例程
- 某些 RNN/cuDNN 专属算子

---

## 6. 性能小贴士（针对 M3 Max）

- 充分利用统一内存架构：CPU 与 GPU 共享内存，避免不必要的数据拷贝。
- 大矩阵乘法、卷积受益最明显；小张量频繁搬运反而更慢。
- `pin_memory` 在 MPS 上没有意义（这是 CUDA 专属参数），不要设置。
- 多线程 `DataLoader` 可用：`num_workers > 0` 正常工作。

---

## 7. 常见问题

### Q1：报 `ImportError: No module named 'torch'`
检查 Python 环境：
```bash
which python3
python3 --version
```
本项目使用的是 miniconda 的 `base` 环境（Python 3.11.10）。

### Q2：报 `torch not compiled with MPS enabled`
确认安装的 wheel 是 `macosx_*_arm64` 版本：
```bash
python3 -c "import torch; print(torch.__file__)"
```
路径中应包含 `arm64`。

### Q3：报 `NotImplementedError: ... for MPS`
见 **第 5 节** MPS 已知限制。

### Q4：想重装 / 升级
```bash
pip3 install --upgrade torch torchvision torchaudio
```

### Q5：想完全卸载
```bash
pip3 uninstall torch torchvision torchaudio
```

---

## 8. 参考链接

- PyTorch 官方站：<https://pytorch.org/>
- MPS 后端说明：<https://pytorch.org/docs/stable/notes/mps.html>
- torchvision 文档：<https://pytorch.org/vision/stable/index.html>
- torchaudio 文档：<https://pytorch.org/audio/stable/index.html>

---

*文档生成时间：2026 年；对应 PyTorch 版本：2.14.0*