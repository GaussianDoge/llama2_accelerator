# 从 TPUv4i 到 PYNQ-Z2 上的五层 LLaMA

原文是 Jouppi 等人发表于 ISCA 2021 的 [*Ten Lessons From Three Generations Shaped Google’s TPUv4i*](https://doi.org/10.1109/ISCA52012.2021.00010)。[作者公开的论文](https://markgottscho.com/cv/papers/2021_NJouppi_ISCA.pdf)与所附 PDF 的标题、DOI 一致。下面按论文印刷页码引用。

## TPUv4i 如何组织硬件

- TPUv4i 用一个 TensorCore 做推理，内含四个 `128×128` 的 systolic MXU（矩阵乘法单元）、VPU（向量计算）、XLU（跨 lane 操作）和 TCS（控制与调度）。矩阵乘法与向量操作有各自的数据通路。每颗芯片的 MXU 规模见表 1（第 2 页）与表 7（第 12 页），整体连接见图 5（第 7 页）。
- 外部 HBM 保存大工作集。片上的 128 MB CMEM 是软件管理的共享暂存区，TensorCore 还配有 VMEM、SMEM、IMEM。芯片内部用 OCI 连接各单元，DMA 在不同存储器之间搬运数据。HBM 通过 DMA 访问，XLA 可以提前将权重从 HBM 搬到 CMEM。论文的 4D DMA 支持源和目的分别设置步长，并用显式同步协调搬运和计算（§3，图 5–6，第 7–8 页及 §7.F，第 12 页）。
- TPUv4i 保留 BF16 和 FP32 支持，同时支持 INT8。论文用 CMEM 开关和 roofline 对照区分访存瓶颈和算力瓶颈（§3，第 8 页，§5，图 10–13，第 9–11 页，以及 §7.A，第 12 页）。这套测量方法也可以用来判断我们的设计先优化计算还是搬运。

图 5 描述的是可执行多种模型的芯片。我们图中的 Embedding、五层 Transformer 和输出采样描述的是模型执行顺序，对应的实现细节以 [`run.c`](../run.c) 为准。

## 怎样对应到我们的设计

| 模型步骤 | PYNQ-Z2 实现建议 |
| --- | --- |
| Embedding → 第一层输入 | 按 token ID 从权重 RAM 读一行 `512×64` 表。本 checkpoint 的 classifier 与 embedding 共享权重，末尾分类时重用同一张表。 |
| 每层 RMSNorm → Wq/Wk/Wv → RoPE → GQA → Wo | 让同一个 GEMV（矩阵乘向量）单元依次做 `64×64`、`32×64`、`32×64`、`64×64` 四个投影。RoPE 旋转 Q 和 K。每层缓存 K/V，8 个 Q head 两两共享 4 个 KV head，`kv_head = q_head / 2`。先在软件做 attention 点积、Softmax 和加权求和，也可在后续把其中的点积复用到 MAC 上。 |
| 残差 → RMSNorm → SwiGLU FFN → 残差 | 同一 GEMV 单元依次做 `W1[172][64]`、`W3[172][64]`、`W2[64][172]`，把 SwiGLU 和残差当作单独的向量计算。残差分支的输入在相加之前需要保留。 |
| 最终 RMSNorm → Linear → 输出 token | 用同一 GEMV 做 `512×64` 的分类，得到 512 个分数。应用量化 scale 后，采样可由 ARM 处理。Greedy 解码可以对缩放后的分数直接做 argmax。 |

上面的尺寸来自 `stories260K.bin` header 与 [`extract.py`](../extract.py) 的 tensor 布局，GQA 和逐层运算来自 [`run.c`](../run.c)。[`linear.sv`](../../src/linear.sv) 现有一个 [`mac.sv`](../../src/mac.sv) 实例、同步取数和逐行输出。尺寸目前是综合参数。要让同一份硬件在运行时处理表中不同矩阵，建议加入小描述符 `{weight_base, rows, cols, row_stride, scale_base}`，启动时锁存参数。INT8 权重地址由 `weight_base + row * row_stride + col` 得到；顺序读取时也可用递增地址。第一次用 ARM 调度验证，随后可由一个 PL 状态机遍历五层。

## 第一版优先做什么

1. **先用 BRAM 做 INT8 基线。** 启动时把模型装入片上 RAM，或者用同步 ROM 初始化静态权重。用当前 checkpoint 实际运行 exporter，得到 259,328 个矩阵权重、3,512 个 UINT16 行 scale 和 2,432 B 的 INT16 Norm/RoPE 常量，共 262.48 KiB。若 K/V 每元素各用 1 byte，五层、64 位置、32 KV 通道总共再用 20 KiB，合计约 282.48 KiB，另计 KV scale 和中间缓冲。这值得用 PYNQ-Z2 的 140 个 BRAM 块做综合验证。实际占用取决于位宽、端口和分 bank。checkpoint 的位置上限是 512，当前 exporter 只写前 64 行 RoPE。扩展上下文时也要调整 RoPE 和 KV 缓冲。[导出与内存统计](../extract.py) · [AMD Zynq-7000 资源表](https://docs.amd.com/r/en-US/ug585-zynq-7000-SoC-TRM/PL-Resources-by-Device-Type)
2. **用同一套取数与缩放跑通各矩阵。** 现有 `wq_layer0.mem` 存 FP32 位模式。INT8 要从 `int8.bin` 按 `int8.json` 中的偏移与行距取。共享 classifier 通过 `aliases` 找到 embedding 表。在激活整向量使用一个 scale 的设定下，真实输出近似 `acc[i] × weight_scale[i] × activation_scale`。残差前把两边对齐到相同尺度。先和 Python 的整数累加比较，再和 FP32 的中间张量比较，至少用两个连续 token 检查 KV 的读写与因果范围。最开始可把 RMSNorm、RoPE、Softmax 和 SwiGLU 留在 ARM 上以建立精度基准。[量化与布局代码](../extract.py) · [FP32 运算参考](../run.c)
3. **测出瓶颈之后再扩并行度。** 五层投影、FFN 和末尾 Linear 每 token 合计 259,328 次 MAC、3,512 行结果。按当前 `READ → ACCUMULATE` 每项两拍、每行 `EMIT` 一拍推算，矩阵部分约 522,168 拍，假设 100 MHz 约 5.22 ms。整机还包含启动、KV attention、向量操作和数据搬运。记录实际每 token 延迟、MAC 等待数据周期、LUT/DSP/BRAM。如果 BRAM 供数跟得上，先尝试读与累加重叠，再评估 2–4 个 MAC 及相应的存储宽度。若工作集变大，DDR 可放完整权重，再用 AXI DMA 分块搬到 BRAM。需要隐藏搬运延迟时可用双缓冲。[现有串行 RTL](../../src/linear.sv) · [PYNQ DMA 文档](https://pynq.readthedocs.io/en/v3.1/pynq_libraries/dma.html)

对该 checkpoint，exporter 报告 INT8 矩阵权重的合并相对 L2 误差为 0.5986%，INT4 为 10.8683%。该指标衡量权重重建。生成质量要用 logits、选出的 token 或完整输出另行验证。用这份 INT8 布局跑第 0 层时，Wq、Wk、Wv 的权重起始字节分别是 33,792、38,016、40,128，行距都是 64。实际集成从 JSON 生成地址。

论文可作为分开设计矩阵计算、向量操作与分层存储的依据。对于五层、单 token 解码的原型，可从一套 MAC 和板载 BRAM 开始，用实测延迟决定是否扩展为多 MAC 或接 DDR。TPUv4i 的大阵列、HBM、4D DMA 和多芯片互连服务于其数据中心工作负载。
