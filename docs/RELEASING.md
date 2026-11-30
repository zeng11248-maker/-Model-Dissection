# GitHub 发布步骤

源码目录可直接作为新 GitHub 仓库的根目录。先检查 git status，确认 runtime、runs、cache、models/imported、assets/weights 没有被加入提交。已有 .gitignore 不会自动撤销之前追踪过的文件；本次提供的源码目录没有 Git 历史。

推荐：提交源码后创建 v1.0.0 标签，在 Releases 中上传源码 ZIP、Windows x64 便携包、校验文件与验收结果。GitHub 自动生成的 Source code ZIP 不含 Python 环境和权重，不应标注为“下载即可运行”。

大包可用多个分卷附件。必须附合并脚本和每卷 SHA256，用户下载全部卷后在同一目录合并并解压。便携包内保留 .py、配置、上游许可及运行库许可，不能只提供不含可读源码的封装程序。

发行前核验：

1. 在中文且带空格的新目录解压；移除 PYTHONPATH / PYTHONHOME，禁用 user site。
2. 用包内 Python 检查 sys.path 与实际包位置均在包内；执行 doctor.py，包括 CPU deform_conv2d。
3. 启动 HTTP 服务，检查导入界面、候选入口扫描、源码复制、权重加载和错误提示。
4. 导入示例模型，使用合成图，确认 raw final Tensor 与无 Hook 的同一模型输出一致。
5. 使用第二张图重复运行并读取历史；分别核验内置 YOLO / DCNv2 / D-FINE 适配器。
6. 停止服务，再打开并验证历史仍可读。发布包不附验收生成的实验与导入模型。

当前验收是在现有 Windows 主机的独立迁移目录运行，不等同于全新 Windows 虚拟机验收。发行说明必须保留该边界；若要承诺无需其他系统组件，应再在干净虚拟机核验 Microsoft VC++ 运行库等系统依赖。
