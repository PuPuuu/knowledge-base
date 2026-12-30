# Transformer：不再循环，用注意力看完整序列

> 《深度学习由浅入深》系列第十篇，核心论文：Ashish Vaswani、Noam Shazeer、Niki Parmar、Jakob Uszkoreit、Llion Jones、Aidan N. Gomez、Łukasz Kaiser 与 Illia Polosukhin 的 *Attention Is All You Need*（NeurIPS 2017）。
>
> 前置知识：RNN/LSTM、Seq2Seq、Attention、softmax、残差连接、LayerNorm、Dropout 和反向传播。上一篇的 Attention 仍然建立在 RNN 编码器和解码器之上；这一篇要问：**如果 Attention 已经能直接查看序列中的位置，为什么还需要循环？能不能把循环完全去掉？**

## 一、从“循环 + 注意力”到“只有注意力”

在 Seq2Seq 中，编码器需要按时间顺序读完整个输入：

~~~text
x1 -> h1
x2 -> h2
x3 -> h3
...
xT -> hT
~~~

这种结构有两个限制：

1. **时间方向难以并行**：计算 $h_t$ 必须等待 $h_{t-1}$；
2. **信息传播路径长**：第 1 个词要影响第 T 个词，必须经过 T 步循环。

Bahdanau 等人引入 Attention 后，解码器可以直接查看编码器的多个位置，但编码器仍然需要 RNN 逐词读取。Transformer 的问题是：既然每个位置之间都可以通过注意力直接交互，为什么不直接让序列中的所有位置互相查看？

Transformer 保留了编码器—解码器的整体框架：

~~~text
输入序列 -> Encoder -> 编码表示
输出序列 -> Decoder（查看自身前缀和编码表示）-> 输出词
~~~

但把 RNN 换成了**自注意力层**。这意味着：

$$
\text{Transformer 不再沿时间递推隐藏状态}
$$

序列中任意两个位置可以在同一层中直接建立联系。训练时，所有位置可以并行计算；推理时，自回归解码仍然需要逐个生成。

---

## 二、自注意力：让序列内部相互查看

### 2.1 Query、Key、Value

输入序列的表示为矩阵：

$$
X\in\mathbb R^{T\times d_{model}}
$$

其中 $T$ 是序列长度，$d_{model}$ 是每个位置的向量维度。

通过三个线性变换得到：

$$
Q=XW^Q,\qquad K=XW^K,\qquad V=XW^V
$$

其中：

- $Q$ 是 Query，表示每个位置“想找什么”；
- $K$ 是 Key，表示每个位置“可以被怎样匹配”；
- $V$ 是 Value，表示每个位置“真正提供的内容”。

虽然 $Q,K,V$ 都来自同一个序列 $X$，但它们经过不同投影矩阵，因此同一位置可以在不同角色中提供不同信息。这是自注意力中经常被忽略的一点。

### 2.2 缩放点积注意力

对每个 query 与每个 key 计算点积：

$$
scores=QK^\top
$$

如果 $Q$ 和 $K$ 的维度是 $d_k$，点积的数值尺度会随 $d_k$ 增大而增大，softmax 容易进入饱和区。因此除以 $\sqrt{d_k}$：

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

逐步看这个公式：

1. $QK^\top$：计算每个 query 与每个 key 的匹配分数；
2. 除以 $\sqrt{d_k}$：控制数值尺度；
3. 按行做 softmax：每个 query 对所有 key 的权重之和为 1；
4. 用权重乘以 $V$：得到每个 query 的加权上下文。

对第 $i$ 个位置：

$$
\alpha_{ij}=\operatorname{softmax}_j\left(\frac{q_i^\top k_j}{\sqrt{d_k}}\right)
$$

$$
z_i=\sum_{j=1}^{T}\alpha_{ij}v_j
$$

### 2.3 一个小例子

假设序列有 3 个词，当前第 1 个位置算出的分数是：

$$
[2,1,0]
$$

softmax 后大致为：

$$
[0.665,0.245,0.090]
$$

那么当前上下文是：

$$
z_1=0.665v_1+0.245v_2+0.090v_3
$$

模型没有只选择一个位置，而是对所有位置做加权平均。权重由当前 query 和各个 key 的匹配程度决定。

### 2.4 为什么自注意力比循环更直接

在 RNN 中，位置 1 的信息传到位置 10，需要经过 9 次状态更新。在自注意力中，位置 10 的 query 可以在同一层直接与位置 1 的 key 比较：

~~~text
RNN：位置1 -> 位置2 -> ... -> 位置10
自注意力：位置10 <-> 位置1（直接计算）
~~~

这使任意两个位置之间的路径长度缩短为常数级。代价是计算量随序列长度平方增长，后面会讨论。

---

## 三、多头注意力

### 3.1 一个头只能学习一种匹配方式

一个注意力头使用一组 $W^Q,W^K,W^V$，得到一套权重。它可能主要学习局部相邻关系，也可能主要学习主语—谓语关系，但只有一个头时，多种关系要挤在同一套权重里。

多头注意力并行使用多组投影：

$$
\operatorname{head}_i=\operatorname{Attention}(QW_i^Q,KW_i^K,VW_i^V)
$$

然后把多个头拼接，再做输出投影：

$$
\operatorname{MultiHead}(Q,K,V)=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_h)W^O
$$

### 3.2 原论文中的维度

Transformer base 模型设置：

$$
d_{model}=512,\qquad h=8,\qquad d_k=d_v=64
$$

每个头把 512 维投影到 64 维，8 个头拼接后仍然是：

$$
8\times64=512
$$

然后再经过一个线性变换回到模型维度。

多头不是简单地“多算几遍同样的注意力”。每组 $W_i^Q,W_i^K,W_i^V$ 都是独立参数，因此不同头可以学到不同的匹配模式。

### 3.3 注意力矩阵的形状

如果：

$$
Q\in\mathbb R^{T_q\times d_k},\qquad K\in\mathbb R^{T_k\times d_k}
$$

那么：

$$
QK^\top\in\mathbb R^{T_q\times T_k}
$$

它的每一行表示一个 query 对所有 key 的分数。做 softmax 后，再乘以 $V\in\mathbb R^{T_k\times d_v}$，得到：

$$
\mathbb R^{T_q\times d_v}
$$

如果是自注意力，通常 $T_q=T_k=T$；如果是交叉注意力，$T_q$ 是解码器长度，$T_k$ 是编码器长度。

---

## 四、位置编码：没有位置，注意力会变成词袋

### 4.1 自注意力本身不关心顺序

如果没有位置信息，把输入序列中的两个词交换位置，注意力计算只是在交换矩阵的行和列，整体表示的集合关系没有改变。模型无法区分：

~~~text
狗 咬 人
人 咬 狗
~~~

因此需要把位置信息注入表示。

### 4.2 原论文的正弦位置编码

对位置 $pos$ 和维度索引 $i$，使用：

$$
PE_{(pos,2i)}=\sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos,2i+1)}=\cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

然后与词嵌入相加：

$$
X_{pos}=E_{word}+PE_{pos}
$$

位置编码和词嵌入形状相同，都是 $d_{model}$ 维。

这种正弦设计有两个特点：

- 不同位置使用不同频率的正弦、余弦模式；
- 相对位置可以通过三角恒等式表达，模型有可能学习相对位置关系。

现代模型也会使用可学习位置编码、相对位置编码或旋转位置编码（RoPE）。但共同点不变：**必须让模型知道序列中的位置或相对位置。**

### 4.3 位置编码不是“附加在输出上的标签”

位置编码直接加到输入表示上，参与后续所有自注意力层。它不是只在最后分类时告诉模型一个位置编号，而是在每一层都可以通过 key、query、value 的交互使用。

---

## 五、编码器层：自注意力 + 前馈网络

原论文的编码器由 $N=6$ 个相同层堆叠。每层有两个子层：

~~~text
输入 X
  |
Multi-Head Self-Attention
  |
残差相加 + LayerNorm
  |
Feed Forward Network
  |
残差相加 + LayerNorm
  |
输出
~~~

### 5.1 自注意力子层

编码器对输入序列做自注意力：

$$
U=\operatorname{MultiHead}(X,X,X)
$$

$X,X,X$ 分别对应 Query、Key、Value 都来自同一个编码器序列。

### 5.2 残差连接与 LayerNorm

原论文的写法是：

$$
\operatorname{LayerNorm}(X+\operatorname{Sublayer}(X))
$$

其中 `Sublayer` 可以是自注意力或前馈网络。

残差连接让输入有一条直接路径；LayerNorm 让每个位置的表示保持稳定。这里使用的是 LayerNorm，而不是 BatchNorm，因为序列长度可变，LayerNorm 不依赖 batch 中的其他样本。

后续研究常使用 pre-LN：

$$
X' = X + \operatorname{Sublayer}(\operatorname{LayerNorm}(X))
$$

但原论文的基础结构是 post-LN。阅读实现时要确认用的是哪一种。

### 5.3 前馈网络

每个位置分别通过同一个前馈网络：

$$
\operatorname{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2
$$

原论文设置：

$$
d_{model}=512,\qquad d_{ff}=2048
$$

也就是先把每个位置从 512 维扩到 2048 维，经过 ReLU，再投影回 512 维。

注意，FFN 在每个位置独立作用，不直接混合不同位置；位置之间的信息交换主要由注意力完成。

---

## 六、解码器层：掩码自注意力 + 交叉注意力

解码器也由 $N=6$ 层组成，但每层有三个子层：

~~~text
输出前缀 Y
  |
Masked Multi-Head Self-Attention
  |
残差 + LayerNorm
  |
Cross-Attention（Q 来自解码器，K/V 来自编码器）
  |
残差 + LayerNorm
  |
Feed Forward Network
  |
残差 + LayerNorm
  |
输出
~~~

### 6.1 因果掩码

训练时，解码器可以一次看到完整的目标序列；但生成第 $i$ 个词时，不能看到第 $i+1$ 个及之后的词。

因此需要把未来位置的注意力分数设为负无穷：

$$
\text{score}_{ij}=-\infty,\qquad j>i
$$

softmax 后这些位置的权重为 0。

这就是 masked self-attention。它仍然是自注意力，因为 $Q,K,V$ 都来自解码器目标序列，只是未来位置被屏蔽。

### 6.2 编码器—解码器交叉注意力

解码器的 query 来自目标序列，key 和 value 来自编码器输出：

$$
Q=Y W^Q,\qquad K=H_{enc}W^K,\qquad V=H_{enc}W^V
$$

这样，生成每个目标词时，解码器可以动态查看源序列的不同位置。

### 6.3 输出层

最后一层解码器输出经过线性层和 softmax：

$$
p(y_t\mid y_{<t},x)=\operatorname{softmax}(Wh_t+b)
$$

训练时使用 teacher forcing 和交叉熵；推理时使用上一步生成的词，逐步生成下一个词。

---

## 七、Transformer 的完整结构

原论文 base 模型的配置：

| 项目 | 设置 |
|---|---|
| Encoder 层数 | 6 |
| Decoder 层数 | 6 |
| 模型维度 $d_{model}$ | 512 |
| 注意力头数 $h$ | 8 |
| 每个头的维度 $d_k=d_v$ | 64 |
| 前馈网络维度 $d_{ff}$ | 2048 |
| Dropout | 0.1 |
| 位置编码 | 正弦/余弦 |

整体数据流：

~~~text
源词嵌入 + 位置编码
        |
Encoder x 6
        |
        +----------------+
                         |
目标词嵌入 + 位置编码      |
        |                |
Decoder x 6 <------------+
        |
线性层 + softmax
        |
下一个词概率
~~~

Transformer 不是“把 RNN 的隐藏状态换成注意力”这么简单，而是把整个计算图改成了：

$$
\text{注意力}
\rightarrow
\text{位置前馈}
\rightarrow
\text{残差与 LayerNorm}
\rightarrow
\text{重复堆叠}
$$

---

## 八、为什么 Transformer 能并行

RNN 的时间依赖是：

$$
h_t=f(h_{t-1},x_t)
$$

必须等 $h_{t-1}$ 算完才能算 $h_t$。

自注意力没有这种时间递推。整个序列的 $Q,K,V$ 可以一次矩阵乘法算出：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

因此训练时可以把整个序列并行送入网络。

但要注意：**训练可以并行，自回归推理仍然需要逐步生成。** 生成第 $t$ 个词时，模型需要知道前 $t-1$ 个词；推理阶段仍然存在顺序依赖。

---

## 九、计算复杂度与局限

### 9.1 自注意力的平方复杂度

注意力矩阵大小是：

$$
T_q\times T_k
$$

序列长度为 $T$ 时，计算量和显存大致随 $T^2$ 增长。长文本、长音频和高分辨率图像直接做全局注意力会非常昂贵。

这也是后来出现局部注意力、稀疏注意力、FlashAttention 等优化的原因。

### 9.2 没有循环不等于没有顺序

Transformer 本身不知道顺序，需要位置编码；它也不自动理解因果，需要掩码。去掉 RNN 只解决了“路径短、可并行”的问题，并没有自动解决序列建模的所有问题。

### 9.3 数据与算力需求

Transformer 需要大量数据和计算才能发挥优势。原论文在 WMT 翻译任务上训练 base 和 big 模型，后来 BERT、GPT 等模型进一步展示了大规模预训练的效果。

### 9.4 注意力权重不是完整解释

注意力权重显示了模型在某个计算步骤中如何分配信息，但多层、多头、残差和 FFN 共同决定输出。不能仅凭一张注意力热图就断言“模型因为这个位置而做出决定”。

---

## 十、训练和结果

### 10.1 优化器与学习率

原论文使用 Adam：

$$
\beta_1=0.9,\qquad \beta_2=0.98,\qquad \epsilon=10^{-9}
$$

并使用带 warmup 的学习率：

$$
\text{lr}=d_{model}^{-0.5}\cdot\min\left(\text{step}^{-0.5},\text{step}\cdot\text{warmup}^{-1.5}\right)
$$

论文设置 warmup steps 为 4000。前期学习率线性上升，之后按步数平方根的倒数下降。

这和大模型的训练实践很接近：训练初期参数不稳定，先 warmup；后期学习率逐渐降低，让优化收敛。

### 10.2 正则化

Transformer 使用：

- dropout，base 模型概率为 0.1；
- label smoothing，值为 0.1；
- 残差连接和 LayerNorm；
- 权重共享：输入嵌入、输出嵌入和 softmax 前线性层共享部分权重。

Label smoothing 会让模型不要把正确类别概率推到 1，降低过度自信，在翻译等任务上常能提高 BLEU。

### 10.3 原论文结果

在 WMT 2014 英语—德语和英语—法语任务上，Transformer 报告：

| 模型 | EN-DE BLEU | EN-FR BLEU |
|---|---:|---:|
| Transformer base | 27.3 | 38.1 |
| Transformer big | 28.4 | 41.8 |

这些结果的意义不只是分数高，而是训练成本显著低于当时一些循环模型和卷积模型。

原论文还用不同层数、头数、位置编码和注意力变体做消融实验。一个重要观察是：去掉位置编码或减少注意力头会降低效果，说明位置信息和多头结构都不是装饰。

### 10.4 为什么 Transformer 改变了后续研究

Transformer 之前，序列模型的主流是 RNN/LSTM；Transformer 之后，大量模型以注意力堆叠为基础：

~~~text
Transformer Encoder -> BERT
Transformer Decoder -> GPT
Encoder-Decoder -> T5、原始翻译模型
Vision Transformer -> 图像 patch 序列
~~~

它把“序列建模”从“按时间递推”改成了“通过注意力在位置之间交换信息”。

---

## 十一、用 PyTorch 实现多头自注意力

下面代码实现一个最小多头注意力模块，适合理解张量形状。

~~~python
import math
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # x: [B, T, D]
        B, T, D = x.shape
        x = x.view(B, T, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # [B, h, T, d_k]

    def forward(self, x, context=None, mask=None):
        # context=None: self-attention
        # context 非空: cross-attention，Q 来自 x，K/V 来自 context
        B, T, D = x.shape
        kv_source = x if context is None else context

        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(kv_source))
        v = self.split_heads(self.v_proj(kv_source))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            # mask 中 True 的位置被屏蔽
            scores = scores.masked_fill(mask, -1e9)

        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)  # [B, h, T, d_k]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out), weights
~~~

### 11.1 检查自注意力和交叉注意力

~~~python
attn = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(2, 10, 512)
self_out, self_weights = attn(x)
print(self_out.shape)       # [2, 10, 512]
print(self_weights.shape)   # [2, 8, 10, 10]

enc = torch.randn(2, 12, 512)
cross_out, cross_weights = attn(x, context=enc)
print(cross_out.shape)      # [2, 10, 512]
print(cross_weights.shape)  # [2, 8, 10, 12]
~~~

这两个输出直接对应前面的区别：

- `context=None`：$Q,K,V$ 都来自 `x`，是自注意力；
- `context=enc`：$Q$ 来自 `x`，$K,V$ 来自 `enc`，是交叉注意力。

### 11.2 因果掩码

解码器自注意力需要屏蔽未来位置：

~~~python
T = 10
causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
~~~

第 $i$ 行中，$j>i$ 的位置为 True，会被 `masked_fill` 设为负无穷，softmax 后权重接近 0。

### 11.3 位置编码示例

~~~python
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
~~~

这里假设 `d_model` 是偶数。实际模型中通常还会对 embedding 做缩放或使用不同的位置编码方案。

---

## 十二、常见误解

### 误解一：Transformer 没有位置信息

自注意力本身不显式使用位置，但 Transformer 会加位置编码。没有位置编码的纯自注意力更接近“词袋上的关系建模”，无法区分词序。

### 误解二：自注意力就是 Q=K=V

自注意力中 $Q,K,V$ 来自同一个输入序列，但它们分别经过不同的线性变换。把三者直接设成完全相同的向量，会失去分别学习查询、匹配和内容表示的能力。

### 误解三：编码器和解码器注意力一样

编码器使用双向自注意力，可以看到整个输入；解码器自注意力使用因果掩码，只能看当前及之前的位置。解码器还要通过交叉注意力查看编码器。

### 误解四：Transformer 完全解决了长距离依赖

它把任意两个位置的路径缩短到常数级，但全局注意力对长序列的显存和计算是平方级增长。长上下文仍然需要稀疏注意力、分块、近似注意力或其他结构优化。

### 误解五：注意力权重就是模型解释

注意力权重是中间计算量，不是最终因果归因。它可以帮助观察，但不能替代消融实验、梯度分析或严格的可解释性研究。

---

## 十三、怎样阅读原论文

建议按以下顺序阅读 *Attention Is All You Need*：

1. **Abstract 和 Introduction**：为什么不再使用循环；
2. **Section 2 Background**：注意力、卷积和循环的关系；
3. **Section 3.1 Scaled Dot-Product Attention**：核心公式；
4. **Section 3.2 Multi-Head Attention**：多头和投影；
5. **Section 3.3 Position-wise Feed-Forward Networks**：每个位置独立的前馈网络；
6. **Section 3.4 Embeddings and Softmax**：嵌入、位置编码和输出层；
7. **Section 3.5 Positional Encoding**：正弦位置编码；
8. **Section 4 Why Self-Attention**：复杂度与路径长度；
9. **Section 5 Training**：Adam、warmup、dropout、label smoothing；
10. **Section 6 Results**：BLEU 与消融实验。

阅读时把 Transformer 拆成五个部件：

| 部件 | 作用 |
|---|---|
| Self-Attention | 同一序列内部交换信息 |
| Multi-Head | 并行学习多种关系 |
| Positional Encoding | 注入顺序信息 |
| Residual + LayerNorm | 稳定深层训练 |
| FFN | 每个位置独立的非线性变换 |

---

## 十四、本篇小结

Transformer 的核心可以概括为：

1. 用自注意力替代 RNN 的时间递推；
2. 每个位置的 query 与所有 key 匹配，softmax 后加权读取 value；
3. 用多头并行学习不同的关系模式；
4. 用位置编码补回顺序信息；
5. 编码器用自注意力，解码器用掩码自注意力；
6. 解码器通过交叉注意力查看编码器；
7. 每个子层都使用残差连接和 LayerNorm；
8. FFN 对每个位置独立做非线性变换；
9. 训练时可并行处理整个序列，推理时自回归生成仍然逐步进行；
10. 全局注意力带来直接的全局连接，也带来 $O(T^2)$ 的计算成本。

一句话概括：

> Transformer 不是把注意力当成 RNN 的附属工具，而是让注意力成为序列建模的主要计算方式：每个位置通过 Q、K、V 直接和其他位置交换信息，再用位置编码、残差、LayerNorm 和前馈网络把它组织成可训练的深层模型。

**下一篇**：预训练语言模型——GPT、BERT 如何从“预测下一个词”或“填被遮住的词”中学习通用语言表示，以及预训练和微调的基本范式。

---

## 参考文献

### 核心论文

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
2. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
3. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. *NeurIPS*. [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
4. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.

### 后续主线

5. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
6. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving Language Understanding by Generative Pre-Training. GPT-1。
7. Brown, T. B., et al. (2020). Language Models are Few-Shot Learners. *NeurIPS*. GPT-3。 [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
8. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press。
9. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*，Transformer 章节。[中文在线版](https://zh.d2l.ai/)
