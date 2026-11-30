# Model Dissection Workbench / 模型源码拆解工作台

导入自己的 PyTorch 模型源码，上传照片，对照真实代码逐步观察中间张量。支持重复实验、逐通道可视化、原始 NPY、源码快照和完整实验导出。

## Windows 便携版：解压后使用

1. 从 Release 下载 **Windows x64 便携包**；它与 GitHub 自动提供的 Source code ZIP 不同。
2. 解压到可写目录，路径可包含中文和空格。保留整套文件，不要只移动启动器。
3. 双击 `start.cmd`，浏览器将打开本机页面。无需另装 Python、无需 GPU，首次载入运行库可能稍慢。
4. 点击 **导入自己的模型源码**，选择源码目录、构建入口、参数、可选权重与图像预处理。
5. 保存后选择新模型，上传照片，点击开始逐层拆解。可查看模块层、原子层与关键函数轨迹。
6. 双击 `stop.cmd` 停止后台服务。实验仍保存在 `runs/`；`create-shortcut.cmd` 创建社区版桌面快捷方式。

先试通流程：选择源码目录 `examples/custom-model`，入口 `model.py:build_model`，参数 `{}`，权重留空。它是可实际运行的未训练小网络，不能用于目标识别。

## 自己的模型如何接入

通用输入契约为单张照片产生的 **float32 BCHW Tensor**。入口可为 `model.py:build_model`，也可为 `models.resnet:MyResNet`；构建参数采用 JSON。返回 `torch.nn.Module`，输出可以是 Tensor 或包含 Tensor 的 list / tuple / dict。

纯 `state_dict` 权重可直接加载；如果 checkpoint 是 `{'model': ...}`，参数键填 `model`。模型按 strict=True 加载，不隐藏丢失参数与形状不匹配。架构和权重必须匹配。

复杂项目可以提供一个小适配文件，返回 `{'model': nn.Module, 'preprocess': callable, 'metadata': {...}}`。多输入、特定框架的 batch 数据结构或特殊输出应由图像入口包装器转换。详情见 [适配器契约](docs/ADAPTERS.md)。不承诺任意源码仓库零配置接入。

框架和依赖范围：当前通用记录器针对 PyTorch eager 前向。ONNX / TensorRT、纯 TensorFlow、torch.compile 融合内核、纯文本输入不在此入口范围。包含额外 Python 包或 C++/CUDA 自定义算子的模型，需要安装其依赖，或指定自己已配置的 Python 解释器。导入和运行源码会在本机执行其构建入口，只使用可信项目；工作台不会自动执行 train.py 或自动安装项目 requirements。

源码导入将选择目录中的代码 / 配置等文本文件复制到 `models/imported/`，排除 Git、虚拟环境、数据集、运行记录与缓存；权重作为单独文件复制。不要只选择一个缺少相对导入依赖的 .py 文件所在子目录；相对包导入请使用 `package.module:function` 入口。超过 300 MiB 或 20000 文本文件需先精简。导入界面可扫描候选入口，扫描仅解析 AST，不执行源码。

## 记录与解释的实际范围

- 所有实际执行 `nn.Module` 的输出；共享模块保留每次调用。
- 选定的分流、拼接、残差、矩阵乘法、softmax、DCNv2 与 grid sampling 等底层运算。不是每一行 Python 或每个 ATen 算子。
- 显示真实 forward、输入输出形状、数值统计和张量来源。内置模块有中文解释；未知自定义模块不会仅凭名字猜测语义，可用 `model_notes.json` 补充自己的解释。
- 原始 Tensor 按实际 dtype 保存为 NPY；PNG 采用独立 1%–99% 分位拉伸。颜色不能跨层比较绝对强弱。
- 4D 特征默认按 BCHW 解释，token / 注意力 / 检测输出按矩阵查看。特殊布局需适配，不应把所有输出当作原图空间。
- 默认输入 320，支持 224 / 640。单次张量保存上限 4 GiB，完整轨迹可能产生大量文件；磁盘空间应留足。

## 随附示例

保留 YOLO26n Backbone4 DCNv2、官方 YOLO26n、D-FINE-S 的实际源码和专用适配器。Windows 便携包附相应示例权重；源码仓库不含大权重，缺失时对应入口会禁用，仍可导入自己的模型或运行未训练示例。资源清单见 `assets/weights-manifest.json`。

## 源码安装

推荐 Windows x64、Python 3.13。安装 Python 后运行 `setup.cmd` 创建独立 `.venv` 并安装 `requirements.txt`，再运行 `start.cmd`。随包环境的精确版本清单在 `requirements-windows-py313.lock.txt`；CUDA 构建的 torch / torchvision 需使用对应官方 wheel 源，不能假设默认镜像含相同构建。

源码安装需要能访问依赖下载源。全新下载重装依赖并未替代便携包验收；普通用户优先使用自带 runtime 的发行版。

Windows 便携版基于已实际运行的 Python 3.13.15、PyTorch 2.14.1+cu130、TorchVision 0.29.1+cu130，默认在 CPU 上执行；包含 CUDA 运行库以保留当前已验证构建，体积较大。未把它宣传为精简 CPU wheel 包，未验证 macOS / Linux 或所有 Windows 机器。

## 文件与维护

`model_import.py` 管理用户模型；`adapters.py` 负责模型和预处理；`profiles.py` 只引用发行目录内的资源；`recorder.py` 捕获和保存；`server.py` 提供仅本机的 HTTP API；`static/` 为离线前端。`diagnose.cmd` 检查运行环境和真实 CPU DCNv2 算子；后台日志位于 `cache/service.log`。

服务只绑定 127.0.0.1，端口被占用时启动器会在随后端口查找空闲位置。相同发行目录已启动时复用服务。请勿把本机源码执行工具直接开放到公网。

上传 GitHub：提交本目录的源码、文档、许可与 vendor 源码。`.gitignore` 已排除 runtime、用户模型、权重、缓存和实验。运行环境与便携包放在 Release；若附件超过平台单文件限制，使用分卷或外部下载。具体发布步骤见 [发布说明](docs/RELEASING.md)。

## 许可

发行项目按 AGPL-3.0 发布，完整文本见 [LICENSE](LICENSE)。第三方代码与运行库保留各自许可；D-FINE 源码采用 Apache-2.0。清单及变更见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。示例模型和数据集的许可分别遵守其来源，完整 CarDD 数据集与用户图片不随包分发。
