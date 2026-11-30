// Interpret saved observations without changing the model or re-running inference.
const same = (a,b) => JSON.stringify(a)===JSON.stringify(b);
const dims = s => '['+s.join(', ')+']';
const recipes = {
 C3k2DCNv2:['保留 CSP 的多分支融合结构，让内部 3×3 空间卷积使用可学习采样位置。',['实际 forward 继承 C2f：cv1 后 chunk 分流。','修改版 __init__ 把内部 3×3 Conv 替换为 DCNv2Conv，保留 1×1 路径。','在每个 DCNv2Conv 中预测偏移和 mask、执行可变形采样，再融合各分支。']],
 DCNv2Conv:['学习每个位置的采样偏移与调制 mask，使空间采样能够随输入特征变化。',['offset_mask(x) 产生 27 通道：18 个 (dy,dx) 偏移与 9 个 mask logits。','前 18 通道形成 offset；后 9 通道经 sigmoid 变成调制系数。','在 FP32 下调用真实 torchvision deform_conv2d，使用偏移和 mask 采样。','采样结果再经 BN 与原配置激活，生成当前模块输出。']],
 deform_conv2d:['按学习偏移采样并卷积聚合，生成 BN 和激活之前的 DCNv2 响应。',['输入是特征图、卷积权重、偏移和 mask。','按 offset 在规则采样点附近取值，并进行双线性插值。','用 mask 调制采样响应，再按卷积权重累加。']],
 slice:['取出 DCNv2 的偏移或 mask 分支所需的通道。',['查看高亮行，确认是在索引 batch / 通道还是提取 [:18] / [18:]。','切片只选择原张量的一部分；mask sigmoid 是后续独立步骤。']],
 DFINE:['从图像多尺度特征生成目标 query 的类别与边框预测。',['HGNetv2 生成多尺度特征。','HybridEncoder 执行空间注意力和 FPN/PAN 融合。','DFINETransformer 选择 query 并逐层细化边框分布。']],
 HGNetv2:['生成不同空间分辨率的图像特征，供后续编码器进行多尺度融合。',['通过 stem 入口提取局部特征。','依次执行 stages，逐步聚合特征并按配置降采样。','仅收集 return_idx 指定阶段，当前输出项对应其中一个尺度。']],
 StemBlock:['通过卷积与池化两条入口分支产生骨干网络的初始表示。',['stem1 后按源码补边。','分别执行卷积分支与池化分支，拼接两路特征。','stem3 与 stem4 继续投影。']],
 HG_Block:['保留多个深度的特征并聚合，减少只使用最后一层造成的信息丢弃。',['收集原输入以及每个内部 layer 的输出。','沿通道拼接，由 aggregation 融合。','实际 residual 为真时加回输入。']],
 DFINETransformer:['选择目标 query，并把图像 memory 转成逐 query 的边框和类别预测。',['展平并投影多尺度特征，得到 memory 与 spatial_shapes。','从候选中选择 query 并初始化参考点 / 框。','调用各层 decoder 和回归头，输出 pred_logits 与 pred_boxes。']],
 TransformerDecoder:['通过连续的查询更新与边框分布回归逐层细化检测结果。',['每层读取 query、memory 与参考框。','回归头预测边框离散分布，Integral 转为回归量。','按源码更新框与参考信息，在 eval_idx 指定位置生成推理结果。']],
 MultiheadAttention:['用 Q/K 相关权重聚合 V，完成 token 或 query 之间的信息交互。',['检查 query、key、value 的真实输入形状。','执行多头投影和缩放点积注意力；底层可能使用融合算子。','第一个返回值是聚合表示，第二个返回值若存在则是权重矩阵。']],
 HybridEncoder:['把不同尺度图像特征转换并融合，为检测解码器提供联合图像表示。',['input_proj 对齐通道。','选定尺度展平为 token、加入位置编码并做 Transformer 编码。','FPN 从低分辨率向高分辨率传播，PAN 再向下聚合。','当前选择的输出项对应其中一个尺度的融合特征。']],
 MSDeformableAttention:['让目标 query 在多个尺度的少量可学习位置读取图像特征。',['从 query 的线性投影预测 sampling_offsets 和 attention_weights。','softmax 归一化注意力权重。','根据参考框 / 点和 offsets 计算采样坐标。','调用 grid_sample 后加权汇聚；其位置图不等同于原图像素网格。']],
 grid_sampler_2d:['在采样坐标指定的位置读取特征，供可变形交叉注意力聚合。',['采样网格由 query 的参考位置及偏移生成。','在当前尺度的特征图上进行双线性插值。','输出维度含 query 与采样点；不是一张经过修饰的 RGB 照片。']],
 TransformerDecoderLayer:['用 query 交互与图像采样更新检测目标的表示。',['query 间进行 self_attn、残差与归一化。','cross_attn 使用 MSDeformableAttention 读取图像特征。','Gate 融合两路结果。','前馈网络之后再做残差与归一化。']],
 Integral:['把每条边的离散概率分布转换成连续的边框回归量。',['按 reg_max+1 把分布分组。','softmax 归一化离散 logits。','使用非均匀 project 权重计算期望，输出四个回归值。']],
 LQE:['利用边框分布的统计量估计定位质量，对类别分数进行校准。',['对每条边的分布做 softmax。','提取 top-k 概率和均值。','通过 reg_conf 得到质量修正量并加到原分数。']],
 Gate:['根据两路特征生成门控系数，再融合 query 与图像采样结果。',['cat(x1,x2) 后通过线性层和 sigmoid 得到两组门控。','门控分别乘 x1、x2，相加后 LayerNorm。']],
 DFINEPostProcessor:['把 D-FINE 原始预测转换成带类别、置信度和输入坐标边框的候选。',['把归一化 cxcywh 转换为 xyxy，并按当前输入尺寸缩放。','对类别 logits 做 sigmoid。','从 query-class 对中选择 top-300，返回 labels、boxes、scores。']],
 Conv: ['把邻域信息转成可复用的特征响应，并用归一化与非线性为下一块提供输入。', ['self.conv(x)：用可学习卷积核提取局部模式。','self.bn(...)：eval 模式按训练保存的统计量校准通道。','self.act(...)：施加配置的激活函数，返回这个卷积单元的最终特征。']],
 DWConv: ['通过分组卷积处理空间模式，降低全通道连接的计算成本。',['检查卷积的 groups 与输入输出通道数。','按实际分组进行卷积，再执行此单元的 BN 和激活。']],
 Conv2d: ['用训练得到的卷积核组合邻域与通道信息，产生下一层使用的局部特征。',['读取 kernel_size、stride、padding、groups；它们决定采样范围与连接方式。','对每个输出位置的输入邻域进行加权求和，有 bias 时加上偏置。','把计算结果作为新的通道响应输出；通道数不再等于照片颜色数。']],
 BatchNorm2d: ['按训练统计量校准各通道的数值分布，使后续层接收训练时约定的特征尺度。',['当前是 eval：使用 running_mean 与 running_var。','执行减均值、除标准差，再用可学习 γ、β 缩放和平移。','保持张量形状；不要求这张图片的输出均值等于 0。']],
 SiLU: ['引入平滑非线性，允许网络表达仅靠线性卷积无法表示的模式。',['为每个数值计算 sigmoid(x)。','将输入乘以门控值：x * sigmoid(x)。','保持形状；小幅负响应仍可能保留。']],
 C3k2: ['保留一部分输入信息，同时积累内部块生成的新特征，再融合为指定输出通道。',['cv1(x)：投影到分支所需的隐藏通道。','chunk(2,1)：沿通道把输出分成两份，保留旁路。','逐个调用 self.m，并把每次输出加入列表；具体内部块以实际模块树为准。','torch.cat(y,1) 拼接分支，cv2(...) 融合成最终输出。']],
 C2f: ['复用旁路与多级变换特征，再进行通道融合。',['cv1 后沿通道分流。','内部块处理最后一个分支，并保留中间结果。','cat 后经过 cv2 得到当前输出。']],
 C3k: ['融合短路径保留的信息与瓶颈块变换的信息。',['cv1 分支进入 self.m 的瓶颈块。','cv2 产生另一条短路径。','两支 cat 后由 cv3 融合。']],
 Bottleneck: ['变换局部特征；在实际启用残差时叠加输入，让信息沿短路径继续传递。',['先执行 cv1，再执行 cv2。','检查 self.add：只有为真时才计算 x + 分支结果。','返回残差相加或直接变换后的输出。']],
 SPPF: ['在保持当前网格分辨率的同时汇聚不同感受野的上下文。',['cv1 生成用于池化的特征。','同一个 MaxPool2d 连续调用 n 次，每次使用上一次的结果。','把原分支与各次池化结果 cat，再通过 cv2 融合。','只有实际 self.add 为真时才把原输入加回。']],
 MaxPool2d: ['把邻域中的最大响应汇聚到输出位置，扩大每个位置能接收的上下文范围。',['按 kernel_size、stride、padding 划分邻域。','每个窗口取最大值；不使用学习出的卷积权重。','是否缩小网格取决于实际 stride，不能只凭池化名称判断。']],
 C2PSA: ['让部分通道建立空间关系，同时保留另一部分通道的短路径信息。',['cv1 后 split 为 a 和 b。','a 保留，b 经过 self.m 的 PSABlock。','cat(a,b) 后由 cv2 融合。']],
 PSABlock: ['结合空间关系与逐位置前馈变换，更新送往后续模块的特征。',['self.attn(x) 聚合不同空间位置的信息。','根据 self.add 决定是否执行第一处残差。','self.ffn(x) 扩张再压缩通道，并按配置执行第二处残差。']],
 Attention: ['根据位置间的相关权重重新聚合空间特征，补充局部卷积的空间交互。',['qkv 投影，并 reshape / split 成多个头的 Q、K、V。','矩阵乘法得到位置相关分数，缩放后 softmax。','用权重聚合 V，恢复空间形状，并叠加 pe 位置编码。','proj 投影后返回；输出图是聚合后的特征，不是注意力矩阵本身。']],
 Upsample: ['把特征放大到后续跨层融合需要的空间尺寸。',['读取实际 scale_factor / size 与 mode。','按指定插值规则生成更大的网格。','nearest 会复制邻近响应；不会恢复输入照片中已丢失的细节。']],
 Concat: ['把多个来源的特征并列放入同一个张量，供后续层学习如何融合。',['收集输入列表；请对照下方来源与架构路由。','沿指定 dim 拼接，其余维度保持兼容。','返回拼接结果；这里没有进行逐元素相加。']],
 Detect: ['把多尺度特征转成边框与类别数值，为目标检测结果提供候选预测。',['读取三尺度特征，由 box_head 与 cls_head 生成原始预测。','如果存在 one2one 分支，也执行该分支。','实际 end2end 决定使用哪个头进行解码；reg_max=1 时 DFL 为恒等映射。','推理还会做类别 sigmoid；端到端路径再进行 top-k。当前选择的输出可能是预测或原始字典中的张量。']],
 Identity: ['保留数据接口，直接传递张量。',['原样返回输入；这里没有新的特征变换。']],
 Sequential: ['把子模块的顺序计算结果汇总为这个容器的返回值。',['按顺序把前一个子模块输出传给后一个。','显示的是最后的返回值；容器本身没有额外再处理一次照片。']],
 Linear: ['在最后一维重新组合特征，产生新的表示维度。',['执行 x @ weight.T，有 bias 时再加偏置。','Transformer 中具体可能用于 QKV、输出投影或 MLP，请结合路径判断。']],
 LayerNorm: ['在每个样本 / token 的指定特征维内校准数值，供后续注意力或 MLP 使用。',['沿 normalized_shape 指定的维度计算当前输入统计量。','归一化并执行可学习的缩放与平移。']],
 GELU: ['通过平滑非线性门控增加前馈网络的表达能力。',['逐元素计算 GELU。','保持 token 数与特征维形状。']],
 Softmax: ['把分数转换为沿指定维度和约为 1 的权重。',['沿 dim 对分数做指数归一化。','在注意力中，这表示 query 对 key 的分配，不表示识别类别的概率。']],
 TokenAttention: ['让每个图像 patch token 按权重接收其它 token 的信息。',['线性投影 QKV，并拆分多头。','QKᵀ 缩放后 softmax，得到 token 之间的关系。','将权重乘 V，合并各头并进行输出投影。']],
 TokenBlock: ['用注意力交互和 MLP 变换逐步更新 token 表示。',['LayerNorm 后进行注意力，再做第一处残差。','LayerNorm 后进行 MLP，再做第二处残差。']],
 TinyVisionTransformer: ['演示照片从 patch 网格到 token、再经过 Transformer 编码的完整过程。',['patch_embed 把图像分成固定网格并投影。','展平网格为 token 并加入位置嵌入。','经过编码块和最终 LayerNorm；该教学示例未训练。']],
 add: ['把两个兼容张量的数值相加；是否是残差或位置编码由调用位置决定。',['按元素相加，必要时广播。','对照高亮调用行确认相加的两个分支。']],
 cat: ['把多路张量沿一个维度拼接为联合表示。',['读取输入列表与 dim。','拼接指定维度，保留其余维度。']],
 split: ['把一个张量切成多个分支，供不同计算路径使用。',['按 dim 与分块大小拆分。','输出选择器中的每一项是一个分块。']],
 bmm: ['对一组矩阵做乘法，得到相关分数或聚合结果；具体由所属源码确定。',['检查两个输入的矩阵维度是否满足乘法关系。','在注意力里结合调用行辨认 QK 与权重乘 V。']],
 mm: ['通过矩阵乘法重新组合向量表示。',['对两个二维矩阵计算乘积。','查看所属调用行，确认它在投影或注意力中的作用。']],
 _softmax: ['把相关分数转换为注意力权重分布。',['沿指定维度做 softmax。','输出矩阵描述位置关系，不是与原图一一对应的 RGB 图。']],
 sigmoid: ['把逐元素分数映射到 0～1 范围。',['计算 1 / (1 + exp(-x))。','检测头里可用于类别分数，其他位置的语义以调用行判断。']],
 topk: ['从候选数值中选出最高的 k 项，并返回它们的索引。',['按指定维度筛选前 k 项。','输出同时含 values 和 indices；索引本身不是特征强度。']],
};

export function buildOutputNotes(event,output,meta={}) {
 const kind=event.type==='add_'?'add':event.type==='split_with_sizes'?'split':event.type;
 let entry=recipes[kind]||[event.explanation?.detail||'按源码定义变换输入，生成当前张量。',['对照下面的真实执行方法逐句阅读。','结合本次输入输出形状与源码参数确认具体目的。']];
 if(kind==='Conv2d'&&event.path.endsWith('.offset_mask'))entry=['为 DCNv2 预测每个网格位置的采样偏移和调制 mask，而非直接生成用于检测的普通特征。',['3×3 卷积输出 27 个通道。','前 18 个通道给 9 个点分别预测 (dy,dx)。','后 9 个通道是 mask logits，后续 sigmoid 才得到调制系数。']];
 if(kind==='Linear'&&event.path.endsWith('.sampling_offsets'))entry=['根据每个目标 query 预测多尺度注意力的二维采样偏移。',['将 query 线性投影为各头、各采样点的 offsets。','后续将参考点 / 参考框、偏移与尺度约定组合成实际 sampling_locations。']];
 if(kind==='Linear'&&event.path.endsWith('.attention_weights'))entry=['为可变形注意力预测每个采样点的权重 logits。',['线性投影输出原始分数，此时尚未归一化。','后续 softmax 才把这些分数转成汇聚权重。']];
 if(kind==='sigmoid'&&/model\.4\./.test(event.path)&&output.shape?.[1]===9)entry=['把 DCNv2 的 9 通道 mask logits 转换成 0～1 的采样调制系数。',['逐元素执行 sigmoid。','这些系数用于调制卷积采样点，不是车损分割概率图。']];
 if(meta.family==='generic'){
  const sourceFile=String(event.source?.file||'').split(String.fromCharCode(92)).join('/');
  const userModule=event.category==='module'&&!sourceFile.includes('/torch/nn/');
  if(userModule)entry=[event.explanation?.detail||'用户自定义模块，目的需结合源码确认。',['阅读下面实际执行的 forward；类名相同不代表实现与内置示例相同。','按真实输入输出形状和张量来源核对每条分支。','可在导入源码根目录的 model_notes.json 提供经过确认的模块解释。']];
  if(['Softmax','_softmax'].includes(kind))entry=['沿指定维度把数值转成归一化分布；它的语义由调用位置决定。',['计算指数归一化。','可能用于类别、注意力、离散回归或其他分数，不仅凭算子名认定语义。']];
 }
 const inputs=event.inputs||[], first=inputs[0]?.shape, out=output.shape;
 const facts=[`当前显示 ${output.name}，形状 ${dims(out)}，保存类型 ${output.dtype}。`];
 if(first){
  if(inputs.length===1&&same(first,out))facts.push(`本次输入与所选输出形状一致（${dims(out)}）。这只说明维度相同，不代表数值相同。`);
  else facts.push(`本次记录的输入：${inputs.map(i=>dims(i.shape)).join('、')}；所选输出：${dims(out)}。`);
  // Only interpret BCHW as image geometry where this adapter marks the output spatial.
  if(output.layout==='spatial'&&inputs.length===1&&first.length===4&&out.length===4){
   facts.push(`通道 ${first[1]} → ${out[1]}；空间网格 ${first[2]}×${first[3]} → ${out[2]}×${out[3]}。${out[2]<first[2]||out[3]<first[3]?'空间采样变稀，每张响应图的网格更小。':out[2]>first[2]||out[3]>first[3]?'空间网格放大，用于后续计算或分辨率对齐。':'本次保持空间分辨率。'}`);
  }
 }
 const attrs=event.explanation?.attributes||{};
 if('add' in attrs)facts.push(`实际 add=${attrs.add}：${attrs.add?'该模块启用其源码中的残差相加路径。':'该模块关闭其源码中的可选残差相加路径。'}`);
 if(kind==='Detect')facts.push(`本次模型 end2end=${meta.end2end}，reg_max=${meta.reg_max}；以当前所选输出项辨认预测结果与原始中间量。`);
 const display=output.layout==='spatial'?'这张图来自多通道空间特征的数值可视化。':output.layout==='tokens'?'这张图把 token 按适配器定义的 patch 网格排列。':'这张图显示张量矩阵或切片；不应按照片中的像素位置理解。';
 const modeNote=meta.family==='transformer'&&String(meta.weights).includes('随机')?' 本模型随机初始化，不能把响应解释为训练后的识别能力。':'';
 return {purpose:entry[0],steps:entry[1],facts,display:display+' 切换均值、拼图或指定通道会改变显示方式，不会再次执行模型。'+modeNote};
}
