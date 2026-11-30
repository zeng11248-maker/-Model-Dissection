# 自定义模型适配器契约

最简单入口：

```python
from models.network import MyNetwork
def build_model():
    return MyNetwork(num_classes=6)
```

选择该项目目录，填写 `adapter.py:build_model`。依赖同目录源码的模块可被正常导入；包内相对导入请用 `package.adapter:build_model`。构建参数以 JSON 传入，例如 `{"num_classes": 6}`。

若 checkpoint 键为 `ema.module`，可填该键让工作台提取后 strict=True 加载。如果模型构建器自行加载复杂格式，请选“专用工厂 / 适配器自行加载”；工作台将可选权重路径作为 `weights_path` 关键字传入，避免再加载一次。

特殊预处理：

```python
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
def build_model(weights_path=None):
    model = ...  # 构建并按需加载 weights_path
    transform = Compose([Resize((224,224)), ToTensor(),
                         Normalize([.485,.456,.406],[.229,.224,.225])])
    def preprocess(image, size):
        return transform(image).unsqueeze(0)
    return {"model": model, "preprocess": preprocess,
            "metadata": {"note": "使用项目训练时约定的预处理"}}
```

preprocess 接收已转换为 RGB 的 PIL.Image 与界面选择的 size，返回 `[1,C,H,W]` 或 `[C,H,W]` Tensor。也可返回 `{"tensor": x, "image": preview_pil, "metadata": {...}}`。普通返回值的预览只是原图缩放，不保证等于标准化输入；原始 `input.npy` 才是模型实际输入。

如果模型 forward 需要 `images, masks, sizes` 等多个对象，写一个 nn.Module 包装器：对外 `forward(image_tensor)`，在内部构造这些参数并调用原模型。包装器保留原模型为子模块，因此其内部层仍能被 Hook。建议只返回需要分析的张量，避免返回自引用对象或巨大训练状态。模型 forward 内直接调用某个子对象的 `.forward()` 会绕过该子对象的模块 Hook；关键已支持底层运算仍可被观察。

补充模块解释：在导入源码根目录增加 `model_notes.json`：

```json
{"MyNetwork": {"title":"自定义残差分类网络", "detail":"先提取局部模式，再用残差块更新特征，池化后输出类别 logits。", "formula":"stem → residual → pool → linear"}}
```

键可以是模块路径（优先）或类名。注释由模型作者提供，工作台不对未知源码自动生成未经验证的语义结论。对 shape、统计量和真实源码的自动记录不依赖这些注释。

额外依赖：优先为模型创建独立 Python 环境，安装工作台 requirements 及模型自身依赖，再在导入表单中指定解释器。其路径仅对当前电脑有效；如果要再分发这个模型，应同时提供可重建的依赖说明。源码是复制快照，修改原项目后需要重新导入。
