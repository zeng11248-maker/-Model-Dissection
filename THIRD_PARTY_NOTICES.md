# 第三方代码、示例权重与发行说明

本项目包含模型源码和运行期依赖。第三方许可保持独立，不因放入发行包而移除。完整工作台源码按根目录 AGPL-3.0 许可证提供。

| 组件 | 来源与许可 | 位置 / 变更 |
|---|---|---|
| Ultralytics 8.4.210 | https://github.com/ultralytics/ultralytics ，AGPL-3.0 | vendor/yolo_official；保留源码 |
| YOLO26n Backbone4 DCNv2 | 上述 Ultralytics 修改版，AGPL-3.0 | vendor/yolo_dcn；新增 nn/modules/dcn.py，模型解析注册 C3k2DCNv2，YAML 第 4 模块替换 |
| D-FINE | https://github.com/Peterande/D-FINE ，Apache-2.0 | vendor/dfine；原项目记录 commit 956d1709314c2c6a4df6f34de232054578a7449f；保留源码、配置与 LICENSE；新增 CarDD 推理配置 |
| CPython | Python Software Foundation License | 便携 runtime/LICENSE.txt |
| PyTorch / TorchVision 与其他依赖 | 各自许可证 | runtime/Lib/site-packages 对应包及 dist-info/licenses；精确清单见依赖锁文件 |

工作台变更：源码 Hook / 选定算子记录、中文注释、可视化、用户模型导入、路径可迁移和本机启动器。模型记录以 eval / no_grad / CPU 执行，不训练、不替换原模型的学习参数。D-FINE 严格加载原 640 缓存后使用其动态位置编码 / anchors 以支持工作台观察尺寸；在模型之外调用原项目后处理。

便携包附 YOLO26n 官方示例和 CarDD 训练的 DCNv2、D-FINE-S 检查点，名称、尺寸与 SHA256 见 assets/weights-manifest.json。检查点分别沿用其模型来源的许可条件，训练图片和完整数据集不随包提供。用户新增源码与权重由用户确保具有使用 / 分发权限；导入本身不改变它们的原有许可证。

当前发行环境来自已验证安装的可再分发文件，并保留随附许可。第三方依赖版本、来源与实际加载路径由诊断与发行验收记录给出；不声称所有模型、所有操作系统或所有硬件已验证。
