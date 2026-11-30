# Model Dissection Workbench｜模型源码拆解工作台

导入自己的 **PyTorch 模型源码**，上传照片，沿真实执行过程查看中间特征、输入输出形状和对应代码，帮助理解模型内部发生了什么。

适合学习、分析和修改视觉模型的研究者、学生与开发者。已提供 YOLO26n、YOLO26n Backbone4 DCNv2 和 D-FINE-S 的源码与专用适配器，也支持通过构建入口接入自己的模型。

> **本仓库发布的是源码版。** 不包含 Python 便携环境、示例训练权重、数据集和历史实验。下载后需要先安装依赖；模型的额外依赖及权重由使用者准备。

## 主要功能

- **导入自己的源码**：指定源码目录、模型构建函数或类、构建参数、可选权重和图像预处理。
- **细粒度拆解**：查看实际执行的卷积、归一化、激活、内部子模块，以及已支持的残差、拼接、注意力等关键运算。
- **对照真实代码**：显示实际执行的 `forward`、源码位置、输入输出形状、数值统计和张量来源。
- **观察中间输出**：支持均值图、前 16 通道拼图和指定通道；同时保存完整原始张量。
- **重复实验与归档**：反复上传照片，每次独立保存，支持读取历史及导出完整实验 ZIP。
- **补充自己的解释**：通过 `model_notes.json` 给自定义模块添加作用说明。

## 环境与安装

目前主要针对 **Windows x64、Python 3.13、PyTorch eager 模式**。默认使用 CPU，不要求 NVIDIA GPU；包含特殊算子或其他框架依赖的模型，需要另外配置对应环境。

### 1. 下载源码

使用 Git 克隆本仓库，或在 GitHub 页面选择 **Code → Download ZIP**，然后解压到可写目录。

请保留完整目录结构，确保 `README.md`、`server.py`、`static/`、`vendor/` 等位于同一项目根目录。

### 2. 安装依赖

安装 Python 3.13 x64 后，在项目目录双击：

```text
setup.cmd
```

脚本会创建 `.venv` 并安装 `requirements.txt`。也可以在 PowerShell 中手动执行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

依赖安装需要能访问相应包下载源。本项目随附的已验证 Windows 运行环境版本记录在 [requirements-windows-py313.lock.txt](requirements-windows-py313.lock.txt)，其中 PyTorch / TorchVision 为 CUDA 构建；默认包镜像不一定提供相同构建。安装失败时请先核对 Python、PyTorch、TorchVision 的版本与下载源，不要直接混用任意版本。

源码依赖的全新联网安装尚未进行干净系统验收；目前的运行验证基于随项目整理的既有环境，详见下方验证说明。

### 3. 启动工作台

```text
start.cmd
```

浏览器会打开本机页面，默认地址为：

```text
http://127.0.0.1:8766
```

端口被占用时会自动选择后续可用端口，以实际打开的地址为准。

- `stop.cmd`：停止当前工作台的后台服务，保留实验文件。
- `diagnose.cmd`：检查依赖与 CPU DCNv2 算子。
- `create-shortcut.cmd`：安装环境后创建桌面快捷方式。
- `cache/service.log`：查看启动与运行错误。

## 第一次使用：先运行随附的小模型

这个示例不需要下载训练权重，可用于熟悉导入和拆解流程。

1. 点击左侧 **“＋ 导入自己的模型源码”**。
2. 源码目录选择项目中的 `examples/custom-model`。
3. 入口填写 `model.py:build_model`，构建参数填写 `{}`。
4. 权重留空，使用默认预处理，确认信任该示例后保存。
5. 在模型选择器中选中刚导入的模型，上传照片，点击 **“开始逐层拆解”**。
6. 在中间的模块导航区切换模块，查看特征图、源码和输入输出变化。

该示例是**随机初始化的教学网络**，用于观察计算过程，不具有训练后的目标识别能力。

## 导入自己的模型

### 基本要求

构建入口应返回 `torch.nn.Module`，对外接收单张图像的 **float32 BCHW Tensor**，例如 `[1, 3, 320, 320]`。输出可以是 Tensor，或包含 Tensor 的 `dict`、`list`、`tuple`。

例如在自己的项目中提供：

```python
from models.network import MyNetwork

def build_model(num_classes=6):
    return MyNetwork(num_classes=num_classes)
```

假设入口保存在 `adapter.py`，导入时填写：

| 配置项 | 示例 |
|---|---|
| 源码目录 | 自己项目的完整源码目录 |
| 构建入口 | `adapter.py:build_model` |
| 构建参数 | `{"num_classes": 6}` |
| 权重 | 自己训练的 `.pt`、`.pth` 或 `.safetensors` 文件；可留空 |
| checkpoint 参数键 | 纯 `state_dict` 留空；若保存为 `{"model": state_dict}` 则填 `model` |
| 预处理 | 与模型训练、推理时使用的缩放方式和 mean/std 一致 |

也支持 `package.module:ModelClass` 形式的入口。包内使用相对导入时，优先采用这种形式。

权重按 `strict=True` 加载，架构必须匹配。权重不匹配会报错，不会静默忽略参数。

### 特殊模型与额外依赖

多输入模型、特殊预处理、复杂 checkpoint 或框架专用输入，需要提供一个小适配文件，将它们封装成上述图像入口。支持返回：

```python
{
    "model": model,
    "preprocess": preprocess,
    "metadata": {"note": "模型的预处理与输出说明"}
}
```

完整约定与代码示例见 **[自定义适配器文档](docs/ADAPTERS.md)**。

工作台不会自动为任意源码仓库推断正确的构建方式或安装依赖。需要额外 Python 包、C++/CUDA 扩展时，请安装模型依赖，或在导入界面的高级选项中指定已配置好的 Python 解释器。

源码导入后会复制到 `models/imported/`，权重单独复制，形成独立模型副本；修改原项目后需要重新导入。扫描入口仅解析 Python AST，实际构建和推理会执行源码，因此应仅导入可信项目。

## YOLO 与 D-FINE 示例说明

仓库保留以下模型源码、配置与适配器：

- 官方 YOLO26n。
- 在 Backbone 第 4 模块引入 DCNv2 的 YOLO26n 修改版。
- D-FINE-S，包括可变形注意力、分布积分与项目后处理。

**源码仓库不附训练权重。** 对应已训练示例入口在缺少权重时会禁用，这是预期行为；仍可使用未训练教学示例、YAML 构建入口，或导入自己的模型与权重。

内置资源的预期文件名和校验信息见 [权重资源清单](assets/weights-manifest.json)，该清单不是权重下载文件。若自行准备内置权重，放置位置为：

```text
assets/weights/
├── yolo26n.pt
├── dcn-best.pt
└── dfine-best.pth
```

## 结果保存

每次实验保存在 `runs/<实验编号>/`，主要包含：

| 文件或目录 | 内容 |
|---|---|
| `original.png` | 输入原图的 RGB 版本 |
| `input.png` / `input.npy` | 输入预览与模型实际接收的张量 |
| `images/` | 已捕获输出的特征可视化图片 |
| `tensors/` | 原始 NPY 张量，包含完整通道 |
| `trace.json` | 执行轨迹、形状、统计信息与源码元数据 |
| `sources/` | 本次实际使用的源码快照 |
| `report.md` | 逐层解析报告 |

新实验不会覆盖旧实验。页面支持下载完整实验 ZIP，历史记录在服务重启后仍可读取。

## 使用边界

- 当前针对 **PyTorch eager 图像模型**；不是任意模型仓库零配置接入工具。
- 捕获所有实际执行模块的输出及部分关键函数运算，**不等于逐行执行或记录全部底层算子**。
- 内置模块有中文解释；未知自定义模块主要提供真实源码、形状和统计事实。可通过 `model_notes.json` 补充作者确认过的语义说明。
- 卷积后的输出通常是多通道特征，注意力输出也可能是关系矩阵，不能都理解为“处理后的 RGB 照片”。
- 每张可视化独立进行数值拉伸，颜色不能直接用于跨层绝对强度比较；原始数值请查看 NPY。
- 默认输入 320，支持 224 / 640；单次原始张量保存上限为 4 GiB，完整轨迹可能占用较多磁盘。
- 默认 4D 特征按 BCHW 解释。特殊布局、ONNX / TensorRT、纯 TensorFlow、纯文本输入及融合执行路径需要额外支持。

## 项目结构

```text
.
├── server.py                     # 本机 HTTP 服务与实验任务
├── model_import.py               # 自定义模型导入与模型库
├── adapters.py                   # 加载与预处理适配器
├── profiles.py                   # 内置模型资源注册
├── recorder.py                   # 模块 / 关键算子捕获与保存
├── explanations.py               # 内置模块解释
├── launcher.py                   # 启动与停止服务
├── static/                       # 可视化界面
├── vendor/                       # 模型上游源码与许可
├── examples/custom-model/        # 可直接导入的教学示例
├── docs/ADAPTERS.md               # 自定义适配器契约
├── docs/VALIDATION.json           # 当前验收记录
├── requirements.txt              # 源码安装依赖
└── requirements-windows-py313.lock.txt
```

`runtime/`、`.venv/`、训练权重、用户导入源码、缓存及实验记录均不提交到本仓库。

## 验证状态

已在现有 Windows 主机的独立中文 / 带空格目录中验证：外部源码和权重导入、连续图片实验、原始输出数值一致性、源码副本独立、权重不匹配报错、历史记录持久化、启动停止，以及内置 YOLO / DCNv2 / D-FINE 适配器。

上述验证使用整理好的既有运行环境，**尚未完成源码依赖在全新 Windows 系统上的重新安装、干净虚拟机、完整浏览器交互及跨平台验收**。具体记录见 [VALIDATION.json](docs/VALIDATION.json)。

## 许可与致谢

项目按 **AGPL-3.0** 发布，完整文本见 [LICENSE](LICENSE)。

感谢 Ultralytics YOLO、D-FINE、PyTorch 与 TorchVision 等上游项目。第三方源码保留其原有许可声明，D-FINE 源码采用 Apache-2.0。来源、修改与许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。使用和再分发模型源码、权重时，请遵守对应许可。
