# Attention：让解码器按需查看输入

> 《深度学习由浅入深》系列第九篇，核心论文：Dzmitry Bahdanau、Kyunghyun Cho 与 Yoshua Bengio 的 *Neural Machine Translation by Jointly Learning to Align and Translate*（ICLR 2015）。
>
> 前置知识：RNN、LSTM、Seq2Seq、编码器—解码器、softmax、交叉熵和反向传播。上一篇看到，Seq2Seq 把整个输入序列压缩成一个固定维度向量，再由解码器逐步生成输出。本文要回答的是：**如果输入很长，为什么不让解码器在每一步重新查看输入序列，而是只盯着一个向量？**

## 一、固定向量为什么会成为瓶颈

在标准 Seq2Seq 中，编码器读完输入后得到：

$$
v=h_T
$$

解码器只能从这个 $v$ 开始生成：

$$
p(y_t\mid y_1,\ldots,y_{t-1},x)=p(y_t\mid v,y_1,\ldots,y_{t-1})
$$

无论输入是 5 个词还是 50 个词，编码器最终都只交出一个固定维度的向量。

这带来一个直观的问题：输入中的信息要共享有限的维度。输入越长，词序、细节和局部对应关系越难全部保留下来。

例如：

~~~text
输入：The European Economic Area was established in 1994
输出：欧洲经济区成立于 1994 年
~~~

生成“欧洲”时，解码器最需要关注输入的 “European”；生成“经济区”时，需要关注 “Economic Area”；生成“1994”时，需要关注数字 “1994”。

如果编码器已经把整句话压成一个向量，解码器只能从这个向量中恢复这些局部信息。它不能明确地“回头查看”输入的第三个位置。

Attention 的想法是：**编码器不要只给出一个最终向量，而是保留每个位置的表示；解码器在生成每个词时，动态决定要查看哪些位置。**

---

## 二、Attention 的核心计算

### 2.1 编码器输出一组向量

编码器仍然是一个 RNN/LSTM，但这次保留每个时间位置的隐藏状态：

$$
h_1,h_2,\ldots,h_T
$$

其中 $h_j$ 表示输入第 $j$ 个位置附近的表示。Bahdanau 等人使用双向 RNN，因此每个 $h_j$ 同时包含从左到右和从右到左的上下文。

这些 $h_j$ 可以看作一组“输入记忆”。解码器生成每个输出词时，不再只看一个最终状态，而是从这组记忆中按权重读取。

### 2.2 用查询、键和值来理解

现代讲法通常把 attention 写成三个概念：

- **query（查询）**：解码器当前想知道什么；
- **key（键）**：每个输入位置用来匹配查询的特征；
- **value（值）**：真正被加权读取的内容。

在 Bahdanau attention 中，一个自然的选择是：

$$
q=s_{i-1},\qquad k_j=h_j,\qquad v_j=h_j
$$

其中 $s_{i-1}$ 是解码器上一步的隐藏状态。查询与每个 key 比较，得到匹配分数，再对 value 加权求和。

这里 key 和 value 都取 $h_j$，是因为在最初的编码器—解码器模型里，每个输入位置的表示既用来判断“相关性”，也用来提供被读取的信息。后来的模型会把 key、value 分开学习。

### 2.3 对齐分数

对解码器第 $i$ 步和编码器第 $j$ 个位置，计算一个分数：

$$
e_{ij}=a(s_{i-1},h_j)
$$

$a$ 是一个小型前馈网络，表示“上一步解码状态与第 $j$ 个输入表示有多匹配”。Bahdanau 论文使用加性形式：

$$
e_{ij}=v_a^\top\tanh(W_a s_{i-1}+U_a h_j)
$$

其中 $W_a,U_a,v_a$ 都是可训练参数。

这个分数不是固定的，它会随着解码器状态 $s_{i-1}$ 改变。因此同一个输入位置在不同生成步骤可能得到不同权重。

### 2.4 把分数变成权重

对所有输入位置做 softmax：

$$
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k=1}^{T}\exp(e_{ik})}
$$

于是：

$$
\alpha_{ij}>0,\qquad \sum_{j=1}^{T}\alpha_{ij}=1
$$

可以把 $\alpha_{ij}$ 理解成：生成第 $i$ 个输出词时，解码器把多少注意力放在第 $j$ 个输入位置上。

### 2.5 加权得到上下文向量

把所有编码器状态按权重相加：

$$
c_i=\sum_{j=1}^{T}\alpha_{ij}h_j
$$

$c_i$ 是解码器当前这一步读取到的上下文。它不再是固定的 $h_T$，而是由当前查询动态组合出来的向量。

例如有三个编码器状态：

$$
h_1,h_2,h_3
$$

当前注意力权重为：

$$
\alpha=[0.7,0.2,0.1]
$$

那么：

$$
c_i=0.7h_1+0.2h_2+0.1h_3
$$

这一步对三个位置同时保留了部分信息，但主要读取第一个位置。

### 2.6 把上下文送进解码器

解码器下一步的状态更新为：

$$
s_i=f(s_{i-1},y_{i-1},c_i)
$$

然后计算输出概率：

$$
p(y_i\mid\cdots)=\operatorname{softmax}(W_s s_i+b_s)
$$

可以把它和普通 Seq2Seq 对比：

| 普通 Seq2Seq | Attention Seq2Seq |
|---|---|
| 解码器只看固定 $v$ | 每一步计算动态上下文 $c_i$ |
| 输入信息全部压缩到 $v$ | 保留编码器每个位置 $h_j$ |
| 无法直接查看输入某处 | 可按权重查看输入各处 |
| 长序列容易丢失细节 | 长序列有更直接的访问路径 |

Attention 的关键不是“给模型增加了一个可视化工具”，而是改变了解码器每一步的条件信息：从固定向量变成了当前输入相关的加权组合。

---

## 三、为什么这种“软对齐”可以训练

### 3.1 不需要人工对齐标签

机器翻译中，人工可以标注“输入第 3 个词对应输出第 5 个词”，但为大量语料做这种标注成本很高。Attention 不需要显式对齐标签。

它把对齐写成权重 $\alpha_{ij}$，然后让整个系统端到端训练：

~~~text
输入句子 + 目标句子
   -> 编码器
   -> 计算 attention
   -> 解码器预测目标词
   -> 交叉熵损失
   -> 反向传播更新编码器、解码器和 attention 参数
~~~

只要最终翻译损失下降，模型就会学会在生成每个目标词时读取哪些输入位置。

### 3.2 为什么叫“软”对齐

硬对齐是每个输出词只选择一个输入词，例如：

~~~text
输出词 -> 输入位置 4
~~~

这需要离散选择，通常不可导，训练困难。

软对齐允许同时读取多个位置：

$$
\alpha=[0.6,0.3,0.1]
$$

所有位置都参与，但权重不同。因为 softmax 和加权求和都是可微的，梯度可以传回编码器和 attention 网络。

### 3.3 注意力权重是否等于解释

可视化 attention 权重可以帮助我们观察模型关注了哪些位置，但要注意：

- 权重表示模型在计算中使用了多少信息；
- 权重高不一定等于因果上最重要；
- 不同层、不同注意力头的含义可能不同；
- 注意力可视化不是模型行为的完整解释。

因此，它更适合作为分析工具，而不是严格的因果证明。

---

## 四、双向编码器：每个位置都有前后文

Bahdanau 等人的编码器使用双向 RNN：

~~~text
正向：x1 -> x2 -> x3 -> x4
反向：x4 -> x3 -> x2 -> x1
~~~

每个位置把两个方向的隐藏状态拼接起来：

$$
h_j=[\overrightarrow h_j;\overleftarrow h_j]
$$

例如翻译一个词时，不仅知道它前面的词，也知道它后面的词。

对机器翻译这种整个输入已经给定的任务，双向编码器很自然。对自回归语言模型则不能直接使用双向编码器，因为生成第 $t$ 个词时不能看到未来的第 $t+1$ 个词。

---

## 五、训练与推理流程

### 5.1 训练

训练时，编码器读完输入，解码器使用 teacher forcing 读入真实的前一个目标词：

$$
p(y_i\mid y_1,\ldots,y_{i-1},x)=g(y_{i-1},s_i,c_i)
$$

每个输出位置都重新计算一次 attention，得到不同的 $c_i$。所有位置交叉熵损失相加，再反向传播。

### 5.2 推理

推理时，前一个词是模型自己生成的：

~~~text
<BOS>
  -> 解码器状态 s1
  -> 根据 s1 对编码器各位置算 attention
  -> 得到 c1
  -> 预测 y1
  -> 将 y1 作为下一步输入
~~~

注意，Attention 仍然需要解码器一步一步生成，因为下一步的查询 $s_i$ 依赖上一步输出。它解决了“固定向量读不到输入细节”的问题，但没有解决“解码器串行生成”的问题。

---

## 六、原论文结果说明了什么

### 6.1 注意力模型与普通 Seq2Seq 的对比

论文比较了：

- RNN Encoder-Decoder（RNNencdec）：普通固定向量 Seq2Seq；
- RNNsearch：使用 Attention 的编码器—解码器。

论文在 WMT 2014 英语到法语翻译任务上报告，Attention 模型在长句上的改善更明显。例如表中 RNNsearch-50 相比 RNNencdec-50，在测试集上的 BLEU 有明显提升。

论文还报告，RNNsearch-50*（训练更久）在无未登录词子集上的 BLEU 达到约 36.15，而普通 RNNencdec-50 约为 26.71。这些数字说明 Attention 不只是让训练更快，而是让模型能更好利用输入中的局部信息。

### 6.2 为什么长句受益更大

短句中，固定向量还有机会装下全部信息；长句中，一个向量越来越不够用。Attention 保留每个输入位置的表示，解码器在生成不同词时可以重新访问不同位置，因此长句的局部对应关系更容易学。

### 6.3 Attention 权重是否呈现对齐

论文可视化了注意力权重矩阵。结果显示，英语—法语翻译中不少权重集中在近似对角线附近，说明模型学到了大致的顺序对齐；同时也存在非单调对齐，例如形容词和名词顺序不同。

这说明模型不是简单复制位置，而是在学习两种语言之间的软对应关系。

---

## 七、Attention 的常见形式

### 7.1 加性注意力

Bahdanau 论文使用的形式是：

$$
score(q,k)=v_a^\top\tanh(W_aq+U_ak)
$$

它先分别对 query 和 key 做线性变换，再相加、经过 tanh，最后用一个向量投影成标量分数。

优点是 query 和 key 可以有不同的维度，表达能力较灵活；缺点是需要额外的参数和逐元素计算。

### 7.2 点积注意力

如果 query 和 key 维度相同，可以直接用点积衡量相似度：

$$
score(q,k)=q^\top k
$$

维度较大时，点积的数值会变大，softmax 容易饱和。因此 Transformer 使用缩放点积：

$$
score(q,k)=\frac{q^\top k}{\sqrt{d_k}}
$$

其中 $d_k$ 是 key 的维度。

### 7.3 交叉注意力与自注意力

注意力的三个输入可以来自不同位置：

| 类型 | Query 来自 | Key/Value 来自 | 例子 |
|---|---|---|---|
| 交叉注意力 | 解码器 | 编码器 | Seq2Seq 翻译 |
| 自注意力 | 同一个序列 | 同一个序列 | Transformer、BERT |

在 Seq2Seq 翻译中，解码器生成一个词时查询编码器的各个位置，这叫交叉注意力。

在 Transformer 中，一个句子里的每个位置都要和其他位置交互，query、key、value 都来自同一个序列，这叫自注意力。

### 7.4 多头注意力

一个注意力头只能学一种“怎样匹配”的规则。多头注意力并行计算多组：

$$
Q_h=XW_h^Q,\quad K_h=XW_h^K,\quad V_h=XW_h^V
$$

每组得到自己的权重和输出，再拼接：

$$
\operatorname{MultiHead}(Q,K,V)=\operatorname{Concat}(head_1,\ldots,head_h)W^O
$$

不同头可以关注不同关系，例如局部词序、远距离依赖、语法关系等。注意这里说的是模型可能学到不同模式，不是人为规定每个头的功能。

---

## 八、Attention 的代价和局限

### 8.1 计算成本随长度增长

解码器第 $i$ 步需要和所有编码器位置比较，因此单个解码步的注意力计算量大约随输入长度 $T$ 增长。对长度为 $T_x$ 的输入和 $T_y$ 的输出，整个交叉注意力矩阵大小为：

$$
T_y\times T_x
$$

如果 $T_x,T_y$ 都很大，存储和计算成本都会上升。

### 8.2 它没有消除自回归生成

Attention 让解码器可以查看输入，但生成第 $i$ 个输出仍依赖第 $i-1$ 个输出：

$$
s_i=f(s_{i-1},y_{i-1},c_i)
$$

所以解码阶段仍然逐步串行。后来的 Transformer 用自注意力替代循环结构，使训练时可以并行处理整个序列，但自回归推理仍然要逐步生成。

### 8.3 不是所有注意力都等价于“解释”

注意力权重能告诉我们模型在某个计算步骤读取了哪些位置，但不能单独证明模型的最终决策完全由这些位置决定。尤其在多头、多层网络中，权重和因果贡献之间不是简单的一一对应关系。

### 8.4 长序列仍会面临信息稀释

softmax 会让权重分布在所有位置上。当输入很长、候选位置很多时，注意力分数可能被分散；如果某些位置没有被充分区分，模型仍可能漏掉关键信息。

后来的 Transformer 通过位置编码、多头注意力、残差连接和更大规模训练，继续改进长距离依赖建模。

---

## 九、用 PyTorch 实现加性注意力

下面代码实现一个最小的 Bahdanau 风格加性注意力。为了清楚展示形状，假设：

$$
query:[B,1,H],\qquad keys/values:[B,T,H]
$$

~~~python
import torch
import torch.nn as nn

class AdditiveAttention(nn.Module):
    def __init__(self, hidden_dim, attn_dim):
        super().__init__()
        self.Wq = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.Wk = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query, keys, values, mask=None):
        # query: [B, 1, H]
        # keys, values: [B, T, H]
        q = self.Wq(query)              # [B, 1, A]
        k = self.Wk(keys)               # [B, T, A]
        scores = self.v(torch.tanh(q + k)).squeeze(-1)  # [B, T]

        if mask is not None:
            # mask: [B, T], True 表示有效位置
            scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(scores, dim=-1)  # [B, T]
        context = torch.bmm(weights.unsqueeze(1), values)  # [B, 1, H]
        return context, weights
~~~

这里的关键步骤与公式一一对应：

1. `Wq(query)` 和 `Wk(keys)` 分别变换查询和键；
2. 相加后经过 tanh，再投影为每个位置的分数；
3. 对时间维度做 softmax 得到注意力权重；
4. 用权重对 value 加权求和得到 context。

### 9.1 在解码器中使用

~~~python
attn = AdditiveAttention(hidden_dim=64, attn_dim=128)
# query 是解码器上一步状态，keys/values 是编码器全部位置
query = s_prev.unsqueeze(1)         # [B, 1, 64]
context, weights = attn(query, encoder_outputs, encoder_outputs)
# context: [B, 1, 64]
~~~

然后将 `context` 和上一目标词嵌入、上一解码状态一起送入解码器 LSTM。完整训练还需要 teacher forcing、输出词表和交叉熵损失。

### 9.2 带 mask 的变长序列

变长 batch 通常用 padding 对齐到相同长度。padding 位置不应参与注意力计算，所以要用 mask 把它们的分数设为负无穷：

~~~python
scores = scores.masked_fill(~mask, -1e9)
~~~

否则 softmax 会把一部分权重分给无意义的 padding，影响上下文向量。

---

## 十、从 Attention 到 Transformer

Attention 最初是在 RNN Seq2Seq 上引入的：

~~~text
编码器 RNN -> 每个位置的 h_j
解码器 RNN -> 每一步查询 h_j -> 动态 context
~~~

它解决了两个问题：

1. 输入不再必须压缩成一个固定向量；
2. 解码器可以在每一步重新关注输入的不同位置。

但 RNN 仍然存在顺序计算问题。Transformer 进一步提出：

~~~text
完全不用循环，直接用自注意力让所有位置相互交互
~~~

在自注意力中，每个位置都可以同时查询其他位置，因此训练时可以并行计算整个序列。这也是为什么 Transformer 能在大规模数据和硬件上取得更高效率。

Attention 的历史意义可以概括为：

$$
\text{Seq2Seq 固定向量瓶颈}
\rightarrow
\text{动态加权读取输入}
\rightarrow
\text{自注意力与 Transformer}
$$

---

## 十一、怎样阅读原论文

建议按以下顺序阅读 Bahdanau 等人的论文：

1. **Introduction**：固定向量为什么是瓶颈，为什么需要软对齐；
2. **Section 3.1 解码器**：$c_i$ 和 $\alpha_{ij}$ 的公式；
3. **Section 3.2 编码器**：为什么使用双向 RNN；
4. **Section 4 实验**：比较 RNNencdec 与 RNNsearch，关注长句结果；
5. **Section 5 可视化**：看注意力矩阵是否出现合理对齐；
6. **附录模型细节**：了解 attention 打分网络和门控单元的具体形式。

阅读时要把三个量分清楚：

| 量 | 含义 |
|---|---|
| $h_j$ | 编码器第 $j$ 个位置的表示 |
| $e_{ij}$ | 解码器第 $i$ 步对第 $j$ 个位置的匹配分数 |
| $\alpha_{ij}$ | 经过 softmax 后的注意力权重 |
| $c_i$ | 当前解码步骤读取到的上下文向量 |

---

## 十二、本篇小结

Attention 的核心可以压缩成四步：

1. 编码器保留每个输入位置的隐藏状态；
2. 解码器用当前状态和每个输入位置计算匹配分数；
3. softmax 把分数变成权重；
4. 对输入表示加权求和，得到当前上下文。

公式上就是：

$$
e_{ij}=a(s_{i-1},h_j)
$$

$$
\alpha_{ij}=\operatorname{softmax}_j(e_{ij})
$$

$$
c_i=\sum_j\alpha_{ij}h_j
$$

它让解码器不再只依赖固定长度的编码向量，而是能够在每一步动态查看输入。它仍然保留 RNN 解码器的顺序生成，但为后来的 Transformer 自注意力奠定了基础。

一句话概括：

> Attention 不是给 Seq2Seq 增加一个漂亮的解释图，而是让“读取输入”成为一个随当前生成状态变化的可学习操作。

---

## 参考文献

### 核心论文

1. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
2. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. *NeurIPS*. [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
3. Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective Approaches to Attention-based Neural Machine Translation. *EMNLP*. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)
4. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

### 延伸阅读

5. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
6. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press，第 10 章 Sequence Modeling。
7. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*，注意力机制章节。[中文在线版](https://zh.d2l.ai/)
