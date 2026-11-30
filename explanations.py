"""Chinese explanations paired with live module attributes and actual source."""
import inspect
from functools import lru_cache

TEXT = {
 'Conv': ('卷积单元', '先卷积提取局部模式，再用 BatchNorm 按训练统计量校准，最后 SiLU 引入非线性。展开子节点可分别观察三步输出；工作台不融合 BN。', 'y = SiLU(BN(Conv2d(x)))'),
 'DWConv': ('分组 / 深度卷积单元', '按分组独立做空间卷积以降低计算量；groups 等于输入通道时，每个输入通道独立处理。检查下方实际 groups。', 'groups = gcd(Cin, Cout)'),
 'Conv2d': ('局部特征提取', '卷积核在空间滑动，对输入邻域加权求和。stride 控制采样间距，padding 控制边界，groups 控制通道连接方式。输出通道是学习出的响应，不是 RGB 颜色。', 'Hout = floor((H + 2p − d(k−1) − 1) / s + 1)'),
 'BatchNorm2d': ('按通道校准', 'eval 模式使用训练保存的 running_mean / running_var，而不是这张图片的即时统计量。输出可为负数；后续 SiLU 可能原地修改，因此记录器在此立即复制。', 'y = γ · (x − μrunning) / √(σ²running + ε) + β'),
 'SiLU': ('平滑非线性', '对每个数值应用 x·sigmoid(x)。保留小幅负响应，改变数值分布，不改变张量形状。', 'SiLU(x) = x / (1 + exp(−x))'),
 'C3k2': ('分流、变换、拼接、融合', '继承 C2f.forward：cv1 输出沿通道拆成两份；保留旁路，把最后一份送入 m 中的内部块；收集各步输出后 cat，再经 cv2 融合。内部块由实际配置选择 Bottleneck / C3k / Bottleneck+PSABlock，不能只凭名字判断。', 'y = list(cv1(x).chunk(2, 1)); y += m(y[-1]); return cv2(cat(y, 1))'),
 'C2f': ('CSP 特征复用', '分流保留原始信息，串行内部块产生新特征，最后拼接融合。重复次数经过 depth scaling，应查看真实模块树。', 'cv1 → chunk → blocks → cat → cv2'),
 'C3k': ('双分支瓶颈', '一支通过多个 Bottleneck，一支走短路径，两支沿通道拼接后由 cv3 融合。', 'cv3(cat([m(cv1(x)), cv2(x)], dim=1))'),
 'Bottleneck': ('瓶颈与残差', '先 cv1 后 cv2；只有 self.add 为真才加回输入。残差相加要求形状一致，拼接则会增加指定维度。', 'y = cv2(cv1(x)); return x+y if add else y'),
 'SPPF': ('串行空间金字塔池化', 'cv1 降通道；同一个 MaxPool2d 被连续调用 n 次，形成不同感受野；与未池化分支拼接后 cv2 融合。本版本 shortcut=True 且输入输出通道一致时还会加回 x，记录器会保留每次池化调用。', 'cv1 → pool×n → cat → cv2 → optional residual'),
 'MaxPool2d': ('邻域最大响应', '每个窗口取最大值。SPPF 里 stride=1、padding=k//2，所以保持分辨率而扩大感受野；三次 5×5 池化等效感受野为 5、9、13。', 'y[h,w] = max(window(x,h,w))'),
 'C2PSA': ('部分通道注意力', 'cv1 后 split 为 a、b；a 直接保留，b 通过 PSABlock；两支 cat 后 cv2 融合。只对部分通道做注意力以减少成本。', 'a,b = cv1(x).split(...); return cv2(cat([a,m(b)],1))'),
 'PSABlock': ('空间注意力与前馈变换', '先 Attention 并按 add 决定残差，再由两层 1×1 Conv 组成的 FFN 扩张、压缩通道并做第二次残差。', 'x = x + attn(x); x = x + ffn(x)  # if add'),
 'Attention': ('空间自注意力', 'qkv 投影生成 Q/K/V，多头划分并展平 H×W 空间。QᵀK 缩放后 softmax 得到空间相关权重，用权重聚合 V，叠加局部位置编码 pe，再 proj。softmax 输出是位置之间的权重矩阵，不能当 RGB 照片解释。', 'A = softmax(QᵀK / √dk); Y = proj(VAᵀ + PE(V))'),
 'Upsample': ('上采样对齐分辨率', '按实际 mode 放大特征。nearest 复制邻近值，不会恢复下采样丢失的原图细节；供后续跨层融合使用。', 'Hout = Hin × scale_factor'),
 'Concat': ('跨分支特征拼接', '将来自不同路径、空间尺寸一致的特征沿通道维拼接。查看 from 路由辨认输入来源。此操作不进行加权求和。', 'Cout = C1 + C2 + …'),
 'Detect': ('多尺度双分支检测头', '读取 P3/P4/P5。cv2 预测边框，cv3 预测类别；one2one_cv2 / one2one_cv3 为独立的一对一头。当前实际 end2end 决定推理解码路径。reg_max=1 时 dfl 为 Identity，不计算分布积分。输出元组中还包含原始预测字典，不能把所有输出都理解成空间图。', 'features → box / class → decode → sigmoid → top-k (end2end)'),
 'Identity': ('恒等映射', '原样返回输入；例如 YOLO26 reg_max=1 时 DFL 被替换成 Identity。', 'y = x'),
 'Sequential': ('顺序容器', '按注册顺序调用子模块。此节点是容器的最终输出；子节点记录中间计算。父节点不代表额外执行一次计算。', 'x = child_n(...child_1(x))'),
 'Linear': ('特征维线性投影', '对最后一维乘权重矩阵并加偏置。Transformer 中可用于 QKV、输出投影以及 MLP 的通道扩张和压缩。', 'y = xWᵀ + b'),
 'LayerNorm': ('每个 token 内归一化', '沿 normalized_shape 指定的最后几个维度归一化。与 BN 的按通道训练统计量不同，LayerNorm 在当前输入上计算统计量。', 'y = γ(x−μ) / √(var+ε) + β'),
 'GELU': ('前馈网络非线性', '按数值施加平滑门控，维持 token 数与嵌入维形状。', 'GELU(x) = x Φ(x)'),
 'Softmax': ('注意力概率分布', '沿 dim 将分数转换为归一化权重。注意力中每个 query 对所有 key 的权重和约为 1；它不是类别置信度。', 'p_i = exp(x_i) / Σ exp(x_j)'),
 'TokenAttention': ('多头 token 自注意力', '显式展示 QKV 线性投影、按头拆分、QKᵀ、缩放、softmax、AV 以及输出投影。此教学模型权重未经训练。', 'softmax(QKᵀ / √dk)V'),
 'TokenBlock': ('Transformer 编码块', 'Pre-Norm：LayerNorm → 多头注意力 → 残差；LayerNorm → MLP → 残差。', 'x += Attention(LN(x)); x += MLP(LN(x))'),
 'TinyVisionTransformer': ('视觉 Transformer 教学示例', '16×16 patch 卷积生成嵌入，展平为 token 序列，加可学习位置嵌入，再进入两个编码块与最终 LayerNorm。随机初始化，只用于理解计算。', 'patch → tokens + position → blocks → norm'),
}
OPS = {
 'add': ('逐元素相加', '残差连接或偏置 / 位置编码相加，具体语义请看所属模块与源码调用行。形状允许广播，不增加通道数。', 'y = a + b'),
 'cat': ('张量拼接', '把输入序列沿 dim 拼接；其余维度必须兼容。来源可能是 CSP 分支、多尺度特征或检测预测。', 'torch.cat(tensors, dim)'),
 'split': ('分支切分', '沿指定维度拆分张量，输出列表中的每一份都单独保存。chunk 在底层也可能表现为 split。', 'x.split(sizes, dim)'),
 'bmm': ('批量矩阵乘法', '注意力的 QK 或 AV 在底层常分解为 bmm；查看形状和所属 Attention 源码，区分相关分数与聚合结果。', '[B,M,K] @ [B,K,N] → [B,M,N]'),
 'mm': ('矩阵乘法', '按最后两维做线性代数乘积；语义由调用位置决定。', '[M,K] @ [K,N] → [M,N]'),
 '_softmax': ('归一化注意力权重', '沿指定维度 softmax。空间注意力里输出包含 query-key 关系，显示为矩阵而非原图位置响应。', 'softmax(scores, dim)'),
 'sigmoid': ('概率映射', '逐元素映射到 0～1；检测头中用于类别分数。', 'σ(x) = 1/(1+exp(−x))'),
 'topk': ('筛选高分候选', '按数值选取前 k 项，同时返回数值和索引。YOLO26 端到端头用它筛选候选，不能与 NMS 等同。', 'values, indices = topk(x,k)'),
}

TEXT.update({
 'C3k2DCNv2':('Backbone 第 4 模块的 CSP + DCNv2','继承 C2f 的分流、内部块、拼接与融合流程；修改版初始化器把内部所有 3×3 Conv 单元替换为 DCNv2Conv，1×1 路径保留。真实变形计算在子节点 DCNv2Conv 中。','CSP split → Bottleneck(DCNv2) → cat → cv2'),
 'DCNv2Conv':('偏移与调制的可变形卷积','offset_mask 预测 27 个通道：前 18 个为 9 个采样点的交错 (dy,dx) 偏移，后 9 个为 mask logits。mask 经 sigmoid 后对采样响应调制；deform_conv2d 使用学习偏移进行双线性采样，随后 BN 和激活。初始化偏移为零、mask=0.5，不代表训练后仍然如此。','offset_mask → offset[18] / sigmoid(mask[9]) → deform_conv2d → BN → act'),
 'DFINE':('D-FINE 检测总入口','真实 forward 顺序为 backbone → encoder → decoder。Backbone 输出多尺度空间特征；编码器融合它们；解码器输出目标 query 的类别 logits 与归一化 cxcywh 边框。未调用 deploy，保留训练结构中的卷积与 BN。','image → HGNetv2 → HybridEncoder → DFINETransformer'),
 'DFINEPostProcessor':('真实项目后处理','在原始 forward 之后单独调用项目的 postprocessor：cxcywh 转 xyxy 并按输入尺寸缩放，类别 logits 做 sigmoid，选取最高分的 300 个 query-class 候选，返回 labels、boxes、scores。显示的框坐标对应工作台缩放后的输入。','cxcywh → xyxy; sigmoid → top-k → gather'),
 'HGNetv2':('分层聚合视觉骨干','stem 后依次执行 stages，仅把 return_idx 指定的 stage 特征加入输出列表。不同输出项是不同空间尺度；选择输出列表可分别查看。','stem → stages → selected feature levels'),
 'StemBlock':('骨干入口与双路降采样','先 stem1，随后一条卷积分支、一条池化分支，按源码补边后 cat，再由 stem3、stem4 提取入口特征。','stem1 → conv/pool branches → cat → stem3 → stem4'),
 'HG_Stage':('层级聚合阶段','根据配置先降采样，再经过多个 HG_Block。每个阶段逐步改变空间分辨率与输出通道。','downsample → HG blocks'),
 'HG_Block':('保留多层输出的聚合块','收集输入与每个内部 layer 的输出，沿通道 cat 后 aggregation 融合；residual 为真时通过 drop_path 后加回输入。','cat([x,layer1,…]) → aggregation → optional residual'),
 'ConvBNAct':('HGNetv2 卷积单元','卷积后执行 BN、实际配置的激活，部分单元还执行 lab 可学习仿射变换。请展开子节点查看真实执行顺序。','conv → bn → act → optional lab'),
 'LightConvBNAct':('轻量空间卷积组合','先用 1×1 卷积组合通道，再用分组 / 深度卷积处理空间信息，降低计算量。','conv1 → conv2'),
 'LearnableAffineBlock':('可学习仿射校准','用可学习的缩放与偏置调整特征，保持张量形状。','y = scale*x + bias'),
 'EseModule':('通道门控','对空间求均值获得通道描述，经过卷积与 sigmoid 生成通道门控，再乘回原始特征。','x * sigmoid(conv(mean_hw(x)))'),
 'HybridEncoder':('尺度内注意力与跨尺度融合','先 input_proj 对齐通道，在选定尺度展平为空间 token，加入位置编码并做 Transformer 编码。随后自顶向下 FPN 和自底向上 PAN 拼接融合，输出三个尺度。','projection → selected-scale encoder → FPN → PAN'),
 'ConvNormLayer':('编码器卷积与归一化','卷积后 BN，再执行配置的激活；保持未部署的原始结构。','conv → norm → act'),
 'ConvNormLayer_fuse':('可部署卷积单元','工作台未调用部署融合，实际执行原始卷积、归一化及激活路径；以本次 forward 源码为准。','conv → norm → act'),
 'VGGBlock':('并行卷积分支融合','未部署结构通常将 3×3 与 1×1 分支相加再激活。当前工作台保持未融合形态，子模块输出可分别观察。','act(branch3x3 + branch1x1)'),
 'RepNCSPELAN4':('跨阶段与层级特征融合','先投影并拆分通道，依次执行内部块并保留中间输出，最后拼接和投影。','cv1 → split → cv2/cv3 → cat → cv4'),
 'ELAN':('层级特征聚合','沿源码的分支路径收集不同深度的特征，再拼接融合。','branches → cat → projection'),
 'CSPLayer':('CSP 短路径与变换分支','一支通过内部块，一支保留短路径，两者相加或融合后输出；具体以真实 forward 为准。','transformed branch + short branch → projection'),
 'SCDown':('空间降采样','先点卷积调整通道，再用步长卷积降低空间分辨率，供 PAN 分支对齐尺度。','pointwise conv → strided depthwise conv'),
 'TransformerEncoder':('空间 token 编码器','将位置编码传给各个 TransformerEncoderLayer，依次更新 token。这里的 token 对应编码器选定尺度的空间位置。','layers(src, position)'),
 'TransformerEncoderLayer':('编码器自注意力与 FFN','加入位置编码后进行 MultiheadAttention，再按配置执行残差、归一化与前馈网络。norm_first 决定前置或后置归一化。','self attention → residual/norm → FFN → residual/norm'),
 'MultiheadAttention':('多头 query-key-value 交互','Q/K 的相关性用于对 V 加权聚合。第一个输出是聚合后的表示；第二个输出若非 None 则是注意力权重，不能把二者当成同一类空间图。部分优化实现使用合并的底层注意力算子。','softmax(QKᵀ/√d)V → output projection'),
 'DFINETransformer':('查询选择与分布细化检测头','把多尺度特征展平，生成候选并选择 top queries，初始化内容与参考点，再交给逐层 TransformerDecoder。eval 输出 pred_logits 与 pred_boxes；训练时的 denoising/辅助损失不会执行。','multi-scale memory → top queries → decoder → logits/boxes'),
 'TransformerDecoder':('逐层边框分布细化','逐个调用解码层，更新 query 表示及边框分布；通过 Integral 将分布转为回归量并更新参考框。以 eval_idx 决定推理输出层。','decoder layers → corner distributions → Integral → refined boxes'),
 'TransformerDecoderLayer':('query 自注意力、跨尺度采样与 FFN','先目标 query 间的自注意力与残差归一化，再做 MSDeformableAttention 读取多尺度图像特征，经 Gate 融合，最后前馈网络与残差归一化。','self_attn → cross_attn → Gate → FFN'),
 'MSDeformableAttention':('多尺度可变形交叉注意力','从 query 预测 sampling_offsets 与 attention_weights；softmax 归一化权重，以参考点/框与偏移确定采样位置。底层 grid_sample 在各尺度双线性采样，再按权重汇聚。其采样机制与 DCNv2 卷积不同。','query → offsets/weights → reference-based locations → grid_sample → weighted sum'),
 'Gate':('双分支可学习门控','拼接 x1 与 x2 后由线性层和 sigmoid 预测两组门控，分别乘两个分支，再相加并 LayerNorm。','LN(sigmoid(g1)*x1 + sigmoid(g2)*x2)'),
 'Integral':('边框离散分布积分','按 reg_max+1 拆分每条边的分布，softmax 后与非均匀 project 权重计算期望，得到 4 个边框回归量。','sum(softmax(logits) * project)'),
 'LQE':('定位质量估计','从边框分布中提取 top-k 概率及均值统计，通过 reg_conf 预测质量分数，再加到类别 logits。','class logits + MLP(distribution statistics)'),
 'MLP':('多层特征投影','顺序执行线性层，按源码在中间层激活；在 D-FINE 中可用于 query 位置、边框回归与质量估计，语义由模块路径决定。','linear → activation → … → final linear'),
 'ReLU':('截断负响应','逐元素保留正值，把负数截成零，保持形状。','max(x,0)'),
 'Sigmoid':('门控或概率映射','把每个数值映射到 0～1。是 mask、通道门控还是类别分数，需要结合所属模块判断。','1/(1+exp(-x))'),
 'Dropout':('推理时保留输入','工作台使用 eval 模式，Dropout 不随机丢弃元素，通常直接传递输入。','eval: y=x'),
})
OPS.update({
 'deform_conv2d':('DCNv2 可变形采样','使用学习到的二维偏移改变规则卷积采样位置，并用 mask 调制每个采样点的响应。此事件是实际 torchvision 算子输出，后续才进行 BN 与激活。','Σ w_k * x(p+p_k+Δp_k) * mask_k'),
 'grid_sampler_2d':('按坐标双线性采样','D-FINE 可变形注意力根据 reference 与 offsets 构造网格，在每个尺度读取少量位置的特征。输出维度可对应 head、query 与采样点，不应按原图像素理解。','grid_sample(feature, sampling_grid)'),
 'slice':('偏移或 mask 通道切片','DCNv2 forward 从 27 通道 offset_mask 中切出前 18 个偏移与后 9 个 mask logits。切片事件也可能包含 batch 或空间维的索引，查看高亮源码行。','offset_mask[:, :18] / offset_mask[:, 18:]'),
 '_scaled_dot_product_flash_attention_for_cpu':('合并执行的缩放点积注意力','底层把注意力的多步计算合并为 CPU 算子。记录其真实输出，不额外伪造一张未显式返回的 attention 权重图。','softmax(QKᵀ/√d)V'),
})

@lru_cache(maxsize=512)
def source_of(cls):
    try:
        method = cls.forward
        lines, start = inspect.getsourcelines(method)
        file = inspect.getsourcefile(method)
        whole = inspect.getsource(cls)
        return {'file': file, 'line': start, 'code': ''.join(lines), 'class_code': whole,
                'method': method.__qualname__}
    except (OSError, TypeError, AttributeError):
        return {'file': '', 'line': 0, 'code': '源码由底层运行库实现。', 'class_code': '', 'method': ''}

def explain(module=None, op=''):
    name = type(module).__name__ if module is not None else op
    title, detail, formula = TEXT.get(name, OPS.get(op, (name, '通用 PyTorch 模块；请结合真实源码、输入输出形状与参数理解。', '')))
    attrs = {}
    if module is not None:
        for key in ('in_channels','out_channels','kernel_size','stride','padding','groups','dilation',
                    'in_features','out_features','normalized_shape','eps','inplace','dim','scale_factor',
                    'mode','add','n','c','num_heads','nc','reg_max','end2end','residual','return_idx',
                    'num_queries','num_levels','num_layers','eval_idx','num_points_list','norm_first','dcn_replaced_paths'):
            try:
                v = getattr(module, key)
                if isinstance(v, (str,int,float,bool,list,tuple)):
                    attrs[key] = v
            except AttributeError:
                pass
    return {'title':title, 'detail':detail, 'formula':formula, 'attributes':attrs}
