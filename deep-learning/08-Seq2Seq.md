# Seq2Seq：把变长输入映射为变长输出

> 《深度学习由浅入深》系列第八篇，核心论文：Ilya Sutskever、Oriol Vinyals 与 Quoc V. Le 的 *Sequence to Sequence Learning with Neural Networks*（NeurIPS 2014）。
>
> 前置知识：RNN、LSTM、隐藏状态、细胞状态、交叉熵、反向传播和时间维度的展开。上一篇解决的是“怎样读一个序列”，这一篇要解决的是：**怎样把一个长度可变的输入序列，转换成另一个长度可变的输出序列？** 机器翻译、文本摘要、对话生成、语音识别都可以写成这种形式。

## 一、为什么普通的序列分类还不够

在上一篇中，RNN/LSTM 可以做情感分类：

~~~text
输入：一段评论
输出：正面 / 负面
~~~

这是“多对一”：输入长度可以变化，但输出只有一个类别。

但机器翻译不是这样：

~~~text
输入：I am reading a book
输出：我正在读一本书
~~~

输入有若干词，输出也有若干词，而且两种语言的词数和顺序不一一对应。输入是变长的，输出也是变长的。

如果用一个 LSTM 读完输入后直接分类，只能得到固定数量的类别；如果让它在每个输入位置输出一个词，又很难处理“输入 4 个词、输出 6 个词”这种长度不一致的情况。

Seq2Seq 的基本思路是拆成两个网络：

~~~text
输入序列 -> 编码器 Encoder -> 中间表示 -> 解码器 Decoder -> 输出序列
~~~

编码器负责读懂输入，解码器负责根据中间表示逐步生成输出。这个框架不要求输入和输出长度相同，也不需要预先指定输出长度。

---

## 二、编码器：把输入序列压缩成一个状态

### 2.1 编码过程

编码器是一个 RNN 或 LSTM。按时间顺序读入输入：

$$
h_t=f(x_t,h_{t-1})
$$

读完后得到一个最终隐藏状态：

$$
v=h_T
$$

这里的 $v$ 是输入序列的固定维度表示。它可以包含编码器最后一层的隐藏状态，也可以把多层 LSTM 的最后一层隐藏状态和细胞状态一起传给解码器。

例如输入：

~~~text
x1 = "I"
x2 = "am"
x3 = "reading"
x4 = "a"
x5 = "book"
~~~

编码器依次更新状态：

~~~text
h1 -> h2 -> h3 -> h4 -> h5 = v
~~~

最终 $v$ 不再保留每个输入词的独立位置，而是把整句话的信息压进一个固定长度的向量。

### 2.2 为什么需要编码器—解码器分开

如果编码器和解码器是同一个 LSTM，输入和输出会共享状态和参数，生成时可能把输入词的原始序列和输出词混在一起。更清晰的做法是使用两个网络：

- 编码器：专门处理输入序列；
- 解码器：专门生成目标序列；
- 编码器最后的隐藏状态作为解码器的初始状态。

这样输入和输出可以有不同词表、不同长度，也可以使用不同的层数或参数。

### 2.3 固定向量是一个压缩瓶颈

不管输入是 5 个词还是 50 个词，编码器最终都要输出一个固定维度的 $v$。这是 Seq2Seq 能处理变长输入的关键，也是它后来的主要瓶颈。

短句子的信息容易压进 $v$；长句子中，前后关系、词序和细节可能互相干扰。解码器第一步只能从 $v$ 开始，之后才逐步生成输出。它无法直接访问输入序列的某个具体位置，除非这个信息已经被编码进 $v$。

这也解释了为什么后面需要 Attention：让解码器在每一步重新查看输入序列的各个位置，而不是只依赖一个固定向量。

---

## 三、解码器：逐步生成输出

### 3.1 条件概率分解

给定输入序列 $x_1,\ldots,x_T$，目标输出是 $y_1,\ldots,y_{T'}$。Seq2Seq 把联合概率分解成：

$$
p(y_1,\ldots,y_{T'}\mid x_1,\ldots,x_T)=\prod_{t=1}^{T'}p(y_t\mid v,y_1,\ldots,y_{t-1})
$$

这个公式表达了一个很自然的生成过程：

- 第 1 步：根据编码表示 $v$ 预测 $y_1$；
- 第 2 步：根据 $v$ 和已经生成的 $y_1$ 预测 $y_2$；
- 第 3 步：根据 $v,y_1,y_2$ 预测 $y_3$；
- 一直生成到结束符号 EOS。

每一步都是一个分类问题：在目标词表上计算 softmax。

$$
p(y_t\mid\cdots)=\operatorname{softmax}(W_yh_t+b_y)
$$

其中 $h_t$ 是解码器在生成第 $t$ 个词时的隐藏状态。

### 3.2 起始符号和结束符号

为了让解码器知道从哪里开始，通常在目标序列前加一个开始符号：

~~~text
<BOS> 我 正在 读 一本书 <EOS>
~~~

第一个解码步骤输入 `<BOS>`，预测“我”；下一步把“我”作为输入，预测“正在”；依此类推。

`<EOS>` 是结束符号。模型预测出 EOS 时停止生成。EOS 让模型能够表示“输出长度为 0、1、2、……”等所有可能长度的序列。

### 3.3 一个翻译例子

输入：

~~~text
I am reading a book <EOS>
~~~

编码器最终得到 $v$。解码器从 $v$ 开始：

~~~text
输入 <BOS> -> 预测“我”
输入“我” -> 预测“正在”
输入“正在” -> 预测“读”
输入“读” -> 预测“一本书”
输入“一本书” -> 预测 <EOS>，停止
~~~

这里输入和输出长度不同，但生成过程仍然统一。

---

## 四、Seq2Seq 是怎样训练的

### 4.1 损失函数

训练时，给定输入序列和目标序列，解码器在每个位置输出一个词表上的概率分布。目标序列中的真实词作为监督信号，损失是各位置交叉熵之和：

$$
L=-\sum_{t=1}^{T'}\log p(y_t^{*}\mid v,y_1^{*},\ldots,y_{t-1}^{*})
$$

其中 $y_t^{*}$ 是目标序列中第 $t$ 个真实词。

如果目标序列是“我 正在 读 一本书 EOS”，训练时每个位置的正确类别是明确的。模型只需要在每个位置学会预测对应的真实词。

### 4.2 Teacher Forcing：训练时喂真实词

训练时，解码器每一步的输入通常不是模型上一步的预测，而是目标序列中上一个真实词：

~~~text
第 1 步：输入 <BOS>，目标“我”
第 2 步：输入“我”，目标“正在”
第 3 步：输入“正在”，目标“读”
~~~

这叫 teacher forcing，或者叫“教师强制”。它的好处是：

- 训练过程稳定；
- 每个位置都能得到正确的上下文；
- 不必等模型先学会生成正确前缀，才能学习后面的词。

但它带来训练和推理之间的差异：

~~~text
训练时：输入真实前一个词
推理时：输入模型自己生成的前一个词
~~~

如果模型在推理早期生成了一个错误词，后面的输入就会偏离训练时见过的分布。这种差异称为 exposure bias，即“暴露偏差”。它不是 Seq2Seq 唯一的问题，却是自回归生成模型普遍存在的训练—推理不一致。

### 4.3 输出词表和输入词表可以不同

在翻译任务中，源语言和目标语言的词表通常不同。Sutskever 等人的模型使用：

- 输入词表约 160,000 个词；
- 输出词表约 80,000 个词；
- 每个词用 1000 维向量表示；
- 编码器和解码器各是 4 层 LSTM，每层 1000 个隐藏单元。

因此仅 LSTM 状态就包含多层信息，作者说模型用 8000 个实数表示一个句子。这个规模在 2014 年非常大，训练需要多块 GPU。

### 4.4 为什么要反转输入句子

原论文有一个很实用的技巧：把源语言句子倒序输入，但目标语言保持正常顺序。

例如：

~~~text
原输入：I am reading a book
反转后：book a reading am I
~~~

这样做的直观原因是，源句开头和译句开头之间的时间距离被缩短，模型更容易学习对应的对齐关系。论文报告，反转输入后训练效果和长句表现都有改善。

需要注意，这是一种训练技巧，不是 Seq2Seq 框架必须遵守的规则。它改变的是优化难度，并没有改变编码器—解码器的基本数学形式。

### 4.5 为什么使用 LSTM 而不是普通 RNN

Seq2Seq 早期也使用 RNN，但 LSTM 在长序列上更容易保留信息。上一篇已经看到：

- 普通 RNN 的隐藏状态反复经过矩阵乘法和 tanh，长期依赖难学；
- LSTM 通过细胞状态和门控，提供更直接的时间路径。

Seq2Seq 的编码器需要把整句话压缩成状态，解码器还需要在生成过程中维持上下文，所以 LSTM 比简单 RNN 更合适。

---

## 五、推理时怎样生成一个句子

训练时可以使用真实的前一个词；推理时没有真实答案，只能根据模型自己已经生成的词继续。

### 5.1 贪心解码

每一步选择概率最大的词：

$$
\hat y_t=\arg\max_{w}p(w\mid v,\hat y_1,\ldots,\hat y_{t-1})
$$

生成过程是：

~~~text
<BOS> -> 概率最高的词 -> 作为下一步输入 -> ...
~~~

贪心解码计算简单，但有一个问题：每一步局部概率最高，不一定让整句话的联合概率最高。

例如第一步选择了概率稍高但后续难以继续的词，可能使整句质量下降。语言生成需要看一整条路径，而不是只看当前一步。

### 5.2 束搜索

束搜索（beam search）在每一步保留概率最高的 $k$ 个候选前缀，而不是只保留一个：

~~~text
beam = 3
第 1 步保留 3 个候选词
第 2 步扩展每个候选，再保留总概率最高的 3 条
第 3 步继续扩展和筛选
~~~

最终从候选中选出分数最好的完整句子。$k$ 越大，搜索越充分，但计算量也越大。

原论文使用从左到右的束搜索解码器，在 WMT 2014 英语到法语翻译任务上报告了约 34.81 的 BLEU。需要注意，这个成绩来自 5 个模型的集成，并且目标词表只有约 80,000 个词，遇到未登录词会被惩罚。

### 5.3 为什么需要 EOS

没有 EOS，模型就不知道该在哪里停止。EOS 让模型可以把不同长度的输出统一成“以 EOS 结束的序列”。

推理时，如果模型一直不生成 EOS，就需要设置最大生成长度，避免无限循环。

---

## 六、Seq2Seq 的固定向量瓶颈

### 6.1 所有输入信息都挤进一个向量

编码器读完输入后得到：

$$
v=h_T
$$

解码器最开始只能使用这个 $v$，之后才通过自己的隐藏状态逐步生成。

这带来一个很自然的困难：

~~~text
输入：很长的句子
编码器：把所有词压成一个固定维度向量
解码器：只能从这个向量恢复全部信息
~~~

如果输入长度增加，句子中的不同词、词序和细节都要共享有限的维度。某些信息会被覆盖，尤其是输入中间或较早位置的信息。

### 6.2 为什么编码器—解码器不是“无限记忆”

LSTM 虽然比普通 RNN 更适合长序列，但它的隐藏状态仍然是有限维度的。Seq2Seq 把整个输入压缩成 $v$，相当于把“读取”和“生成”之间加了一道窄门。

这也是机器翻译中长句更容易出错的原因之一。即使模型能够生成一些长句，也不能保证它保留了输入中的每个重要细节。

### 6.3 Attention 要解决什么问题

Attention 的想法不是只给解码器一个固定向量，而是保留编码器每个位置的隐藏状态：

$$
h_1,h_2,\ldots,h_T
$$

解码器在生成每个词时，根据当前状态计算这些位置的权重：

$$
\alpha_{t,i}=\operatorname{softmax}(score(s_{t-1},h_i))
$$

然后得到当前需要的上下文：

$$
c_t=\sum_{i=1}^{T}\alpha_{t,i}h_i
$$

这样，解码器可以在生成不同词时“重新查看”输入序列的不同位置。输入不再被压缩成只有一个向量，长句中的局部信息也更容易被访问。

下一篇会专门讲这个机制。这里先记住 Seq2Seq 的两个核心问题：

1. 训练时怎样把输入和输出对齐；
2. 推理时怎样把固定向量逐步展开成变长输出。

---

## 七、Seq2Seq 的论文结果和实验设置

### 7.1 原论文的模型规模

Sutskever 等人的模型使用：

- 4 层 LSTM；
- 每层 1000 个隐藏单元；
- 1000 维词向量；
- 输入词表约 160,000；
- 输出词表约 80,000；
- 每个模型约 3.84 亿参数。

论文使用 8 块 GPU，把不同的 LSTM 层和输出 softmax 分布到不同 GPU 上。由于输入和输出词表很大，输出层的 softmax 本身也是计算瓶颈。

### 7.2 为什么反转输入有效

原论文把源语言句子倒序输入，目标语言保持正常顺序。作者的解释是：这样可以让源句和目标句开头部分的对应关系更早出现在时间序列中，从而缩短一些依赖路径。

例如：

~~~text
源句：I am reading a book
反转：book a reading am I
~~~

这个技巧提高的是优化和建模的便利性，不是改变 Seq2Seq 的基本能力。后来 Attention 和 Transformer 使用不同的对齐机制，不再依赖这个技巧。

### 7.3 BLEU 成绩怎样看

论文报告，在 WMT 2014 英语到法语任务上：

- 5 个深层 LSTM 集成的直接翻译结果约为 34.81 BLEU；
- 传统短语翻译基线约为 33.30 BLEU；
- 用 LSTM 对传统系统的 1000 个候选进行重排序，可达到约 36.5 BLEU。

这些数字必须结合实验条件理解：34.81 来自集成模型，不是单个小模型；输出词表只有 80,000，未登录词也会影响 BLEU；36.5 是重排序传统系统候选，不是完全从零生成。

对初学者来说，重点不是记住某个 BLEU 数值，而是理解论文证明了：一个端到端的神经序列模型，可以直接学习从输入句子到输出句子的映射，而不需要手工设计翻译规则和特征。

### 7.4 训练细节

原论文使用：

- 随机梯度下降，没有 Momentum；
- 初始学习率约 0.7；
- batch 中大约 128 个序列；
- 训练若干 epoch 后逐步降低学习率；
- 梯度范数超过阈值时进行裁剪；
- 将长度接近的句子放在同一个 batch 中，减少 padding 浪费；
- 使用多 GPU 训练。

这也说明，Seq2Seq 的成功不仅来自结构，还来自对变长序列、梯度爆炸和计算效率的工程处理。

---

## 八、Seq2Seq 的局限

### 8.1 固定编码状态的信息瓶颈

编码器把所有输入压缩成一个固定维度向量，解码器只能从它开始。输入越长，越容易出现信息拥挤。Attention 正是针对这一点提出的。

### 8.2 训练与推理不一致

训练时使用真实目标词作为下一步输入，推理时使用模型自己生成的词。早期错误会改变后续输入，形成误差累积。

### 8.3 生成过程是自回归的

解码器每一步依赖上一步输出，因此不能像卷积网络一样一次并行计算所有输出位置。生成越长，速度越慢。

### 8.4 词表与未登录词

固定词表无法覆盖所有词。遇到未登录词时，模型只能映射到 UNK 或使用子词切分。现代系统通常使用 BPE、SentencePiece 等子词方法缓解这个问题。

### 8.5 评价指标有限

BLEU 比较的是输出与参考译文的 n-gram 重合，并不完全等价于语义正确、流畅或事实准确。一个句子可能 BLEU 较高但语义不通，也可能有多种合理译法却被低分惩罚。

---

## 九、用 PyTorch 写一个最小 Seq2Seq

下面代码只保留编码器、解码器和 teacher forcing 的核心，便于理解。

~~~python
import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        # src: [batch, src_len]
        embedded = self.embedding(src)
        output, (h, c) = self.lstm(embedded)
        return h, c

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids, h, c):
        # input_ids: [batch, tgt_len]
        embedded = self.embedding(input_ids)
        output, (h, c) = self.lstm(embedded, (h, c))
        logits = self.fc(output)
        return logits, h, c

class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.encoder = Encoder(src_vocab, embed_dim, hidden_dim)
        self.decoder = Decoder(tgt_vocab, embed_dim, hidden_dim)

    def forward(self, src, decoder_input):
        h, c = self.encoder(src)
        logits, _, _ = self.decoder(decoder_input, h, c)
        return logits
~~~

这里 `decoder_input` 通常是：

~~~text
[BOS, y1, y2, ..., y_{T'-1}]
~~~

目标标签是：

~~~text
[y1, y2, ..., y_{T'}, EOS]
~~~

这就是 teacher forcing。训练时把目标序列右移一位，作为解码器的输入。

### 9.1 训练循环

~~~python
model = Seq2Seq(src_vocab=10000, tgt_vocab=8000)
criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for src, decoder_input, target in train_loader:
    optimizer.zero_grad()
    logits = model(src, decoder_input)
    # logits: [batch, tgt_len, tgt_vocab]
    loss = criterion(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1)
    )
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
~~~

`ignore_index=pad_id` 让 padding 位置不参与损失，这在变长序列中很重要。

### 9.2 推理时逐词生成

推理时没有真实的 `decoder_input`，所以每次把模型上一步生成的词再输入：

~~~python
@torch.no_grad()
def greedy_decode(model, src, bos_id, eos_id, max_len=50):
    h, c = model.encoder(src)
    token = torch.full((src.size(0), 1), bos_id, dtype=torch.long)
    outputs = []
    for _ in range(max_len):
        logits, h, c = model.decoder(token, h, c)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        outputs.append(next_token)
        token = next_token
        if (next_token == eos_id).all():
            break
    return torch.cat(outputs, dim=1)
~~~

这个实现采用贪心解码。若改成束搜索，需要在每一步维护多个候选序列及其累计概率。

---

## 十、怎样阅读 Seq2Seq 原论文

建议按以下顺序：

1. **Abstract**：输入序列如何映射到固定向量，再由另一个 LSTM 解码；
2. **Section 2 的模型**：看公式 $p(y\mid x)$ 的条件概率分解；
3. **训练和反向传播**：注意 teacher forcing、EOS、梯度裁剪；
4. **实验部分**：区分单模型、5 模型集成和重排序结果；
5. **反转输入实验**：理解它解决的是优化问题，不是架构必需；
6. **长句讨论**：注意模型在长句上的实际表现与理论瓶颈之间的区别。

阅读时可以把论文拆成四个问题：

| 问题 | 关注点 |
|---|---|
| 输入怎样表示 | 编码器 LSTM 的最终状态 |
| 输出怎样生成 | 解码器按条件概率逐步预测 |
| 训练怎样监督 | 真实目标词 + 交叉熵 + teacher forcing |
| 推理怎样搜索 | 贪心或束搜索 + EOS |

---

## 十一、本篇小结

Seq2Seq 的核心逻辑可以压缩为：

1. 输入序列和输出序列都可以变长；
2. 编码器把输入压缩成一个固定维度向量；
3. 解码器以该向量为初始状态，按概率逐步生成输出；
4. 训练使用 teacher forcing 和逐词交叉熵；
5. 推理使用自回归生成，可用贪心或束搜索；
6. EOS 负责告诉模型何时停止；
7. 固定向量是信息瓶颈，长序列容易丢失细节；
8. 训练和推理的输入分布不同，会产生 exposure bias；
9. Attention 让解码器直接访问编码器各位置，从而缓解固定向量瓶颈；
10. Seq2Seq 奠定了后来编码器—解码器、注意力机制和 Transformer 的基本问题框架。

一句话概括：

> Seq2Seq 先把输入读成一个表示，再从这个表示逐步生成输出；它解决了变长到变长的映射问题，但也暴露了固定长度表示对长序列的限制。

**下一篇**：Attention——解码器为什么不应该只看一个固定向量，而是应该按需查看输入序列的不同位置。

---

## 参考文献

### 核心论文

1. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. *NeurIPS*. [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. *EMNLP*. [arXiv:1406.1078](https://arxiv.org/abs/1406.1078)
3. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
4. Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective Approaches to Attention-based Neural Machine Translation. *EMNLP*. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)

### 延伸阅读

5. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
6. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
7. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press，第 10 章 Sequence Modeling。
8. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*。[中文在线版](https://zh.d2l.ai/)
