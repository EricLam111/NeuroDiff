# NeuroDiff — 通用 AI / YOLO 训练因果差分显微镜（Plan 1 + Plan 2 全栈版）

**NeuroDiff** 将 **方案 1（PhaseScope：奇异学习理论 LLC 相变 + 逐层 ΔCKA + 在线 SAE 特征结晶）** 与 **方案 2（FaithfulTrace：金丝雀反事实前景/背景因果测谎）** 统一到任意神经网络与 **YOLO 目标检测** 的训练过程中，让你看清每一个微小超参改动（`mosaic`、`lr0`、`weight_decay`、`cls_gain`、`box_gain`）在内部引发的真实曲线分化。

---

## 核心架构

1. **Python 探针与耦合种子孪生训练引擎（`neurodiff/`）**
   - `neurodiff/core/probes.py`：线性/空间 CKA、局部学习系数（LLC / $\hat{\lambda}$）、在线稀疏自编码器（Online SAE）、多任务梯度余弦冲突 $\cos(\nabla L_{\text{box}}, \nabla L_{\text{cls}})$、反事实前景忠实度 $S_{\text{faithful}}$。
   - `neurodiff/engine/mini_yolo_trainer.py`：零额外依赖（仅需 `numpy` + `Pillow`）的真实四阶段多任务目标检测反向传播引擎，内置耦合随机种子锁（`CoupledSeedLocker`），几秒内运行真实孪生微调对比并输出反事实 PNG 检测图。
   - `neurodiff/integrations/ultralytics_callback.py`：3 行代码接入真实 **Ultralytics YOLO（v8 / v11 / YOLO26）** 训练（在 RTX 3060 / GPU 上金丝雀探针开销 `< 3%`）。
   - `neurodiff/integrations/pytorch_hook.py`：通用 PyTorch `register_forward_hook` 探针，适配 ResNet、ViT、Transformer、Diffusion 等任意模型。
   - `neurodiff/server.py`：零第三方框架依赖的 HTTP + SSE 实时观测与实验运行服务。
2. **现代 Web 差分观测台（`web/`）**
   - 5 通道同步示波器（支持 **叠加对比 A/B** 与 **纯差值 $\Delta(B-A)$** 一键切换 + 同步 Epoch 滑块 + 自动因果判定横幅）。
   - 金丝雀反事实视觉对比实验室、逐层 ΔCKA & SAE 通道结晶面板、响应式超参敏感度实验台账、中英双语切换。
3. **Chrome Manifest V3 侧边栏伴侣扩展（`chrome-extension/`）**
   - 点击扩展图标直接打开侧边栏，同步本地 NeuroDiff 诊断结论、快速触发预设微调测试，并支持在 TensorBoard / W&B / Ultralytics HUB / Colab / Kaggle 页面一键扫描并高亮敏感超参。

---

## 快速启动

### 1. 生成预设孪生对比数据并启动 Web 工作台
```powershell
cd C:\Users\ericl\Documents\GitHub\NeuroDiff
python scripts\run_demo_twins.py
python -m neurodiff.server --port 8765
```
在浏览器打开：`http://127.0.0.1:8765`

### 2. 加载 Chrome Manifest V3 侧边栏伴侣扩展
1. 打开 Chrome 地址栏输入 `chrome://extensions/`
2. 开启右上角 **开发者模式（Developer mode）**
3. 点击 **加载已解压的扩展程序（Load unpacked）**，选择 `C:\Users\ericl\Documents\GitHub\NeuroDiff\chrome-extension`
4. 点击工具栏 NeuroDiff 图标即可在任意 ML 看板旁打开实时诊断侧边栏。

### 3. 接入真实 Ultralytics YOLO 训练（可选，需在 `.venv` 安装 `torch` 与 `ultralytics`）
```python
from ultralytics import YOLO
from neurodiff.integrations import attach_neurodiff_to_yolo

model = YOLO("yolo11n.pt")
attach_neurodiff_to_yolo(model, twin_id="my_yolo_exp", role="perturbed")
model.train(data="coco128.yaml", epochs=30, seed=2026, mosaic=0.4)
```

### 4. 运行自动化测试
```powershell
cd C:\Users\ericl\Documents\GitHub\NeuroDiff
python -m unittest discover -s tests -v
```
