# GPT 与 BERT：预训练语言模型的两种路线

> 《深度学习由浅入深》系列第十一篇，核心论文：
>
> - Alec Radford、Karthik Narasimhan、Tim Salimans 与 Ilya Sutskever，*Improving Language Understanding by Generative Pre-Training*（2018，GPT-1）
> - Jacob Devlin、Ming-Wei Chang、Kenton Lee 与 Kristina Toutanova，*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*（2018）
>
> 前置知识：Transformer、自注意力、掩码自注意力、FFN、残差连接和 LayerNorm。上一篇解决的是 Transformer 的结构问题；这一篇要解决的是：**如何让一个 Transformer 在大规模无标注文本上先学到通用语言表示，再迁移到分类、问答、句子关系判断等下游任务？**

## 一、为什么需要“预训练 + 微调”

在 GPT 和 BERT 出现之前，很多 NLP 任务需要为每个任务单独设计模型：

~~~text
文本分类：一个分类模型
句子关系判断：另一个模型
问答：又一个模型
命名实体识别：还要重新设计输出层
~~~

这些模型通常需要大量人工标注数据，而且任务之间学到的语言知识不容易共享。

预训练语言模型的思路是分成两个阶段：

~~~text
第一阶段：在大量无标注文本上学习语言表示
第二阶段：把学到的表示迁移到具体下游任务
~~~

第一阶段通常称为**预训练**，第二阶段通常称为**微调**。

GPT-1 和 BERT 都采用这个框架，但走了两条不同路线：

| 模型 | 主要结构 | 上下文方向 | 预训练目标 |
|---|---|---|---|
| GPT-1 | Transformer Decoder | 从左到右 | 预测下一个词 |
| BERT | Transformer Encoder | 双向上下文 | 掩码语言模型 + 下一句预测 |

一个偏向生成，一个偏向理解。理解这两条路线，比记住模型名字更重要。

---

## 二、GPT-1：用“预测下一个词”学习语言

### 2.1 核心思想

GPT-1 的基本问题是：

> 给定前面的词，预测下一个词是什么？

设一个词序列为：

$$
u_1,u_2,\ldots,u_T
$$

模型最大化：

$$
\sum_{t}\log p(u_t\mid u_1,\ldots,u_{t-1})
$$

或者写成窗口形式：

$$
p(u_t\mid u_{t-k},\ldots,u_{t-1})
$$

这里只允许模型看到当前位置之前的词，不能看到未来词。

因此，GPT 使用的是 Transformer 的**解码器结构**，但去掉了编码器—解码器之间的交叉注意力，只保留因果自注意力。

### 2.2 GPT-1 的 Transformer 块

GPT-1 每个 Transformer 块主要包含：

~~~text
文本与位置嵌入
        |
Masked Multi-Head Self-Attention
        |
残差 + LayerNorm
        |
Feed Forward
        |
残差 + LayerNorm
        |
重复 12 层
~~~

其中：

- Masked Self-Attention：只能看当前词及之前的词；
- FFN：对每个位置独立做非线性变换；
- 残差和 LayerNorm：稳定深层计算；
- 位置嵌入：提供顺序信息。

GPT-1 使用的模型规模为：

| 项目 | 数值 |
|---|---|
| Transformer 层数 | 12 |
| 隐藏维度 $d_{model}$ | 768 |
| 注意力头数 | 12 |
| 参数规模 | 约 1.17 亿 |
| 上下文长度 | 512 |

这里的关键是“Masked”：虽然 Transformer 的注意力可以同时看整个输入，但 GPT 通过因果掩码把未来位置屏蔽掉，使每个位置只能利用它之前的信息。

### 2.3 GPT-1 原论文结构图

![GPT-1 原论文 Figure 1](article-assets/gpt1-figure1.png)

> 图片来源：Radford 等人，*Improving Language Understanding by Generative Pre-Training*，Figure 1。左侧是 GPT 使用的 Transformer 解码器块，右侧是把不同任务转换成 token 序列的形式。

这张图包含两个重要信息。

左边是模型本身：

~~~text
Text & Position Embed
        |
Masked Multi Self Attention
        |
LayerNorm + 残差
        |
Feed Forward
        |
LayerNorm + 残差
        |
重复 12 层
~~~

右边是任务适配：GPT 不要求每个任务都发明一种新的网络结构，而是把输入改写成模型能处理的 token 序列，再在输出端接一个线性层。

### 2.4 GPT-1 怎样适配下游任务

GPT-1 的输入是连续 token 序列。对于结构化任务，需要先把不同字段拼接起来：

#### 文本分类

~~~text
Start + Text + Extract -> Transformer -> Linear
~~~

模型读完整段文本，取最后一个位置的表示，送入分类层。

#### 蕴含判断

判断“前提是否推出假设”：

~~~text
Start + Premise + Delim + Hypothesis + Extract
~~~

把前提和假设拼成一个序列，中间用分隔符分开，再取最后位置的表示做二分类。

#### 句子相似度

两个句子没有天然先后关系，因此 GPT 会交换顺序处理两次：

~~~text
Start + Text1 + Delim + Text2 + Extract
Start + Text2 + Delim + Text1 + Extract
~~~

两个表示相加，再送入线性层。

#### 多项选择

对每个候选答案分别构造：

~~~text
Start + Context + Delim + Answer_i + Extract
~~~

每个候选得到一个分数，再在候选之间比较。

这说明 GPT 的适配方式是：**尽量把任务改写成语言序列，而不是为每个任务重新设计一个复杂的网络。**

### 2.5 GPT-1 的局限

GPT-1 采用从左到右的因果注意力，因此：

- 它适合生成，因为生成时本来就不能看到未来；
- 对需要同时理解左右上下文的任务，单向信息可能不够；
- 预训练目标是预测下一个词，不能直接利用右侧上下文来恢复被遮挡的词。

这自然引出了 BERT 的问题：如果让模型同时看左右两边，会不会更适合语言理解？

---

## 三、BERT：让模型同时看左右上下文

### 3.1 核心思想

BERT 的全称是 Bidirectional Encoder Representations from Transformers，即“基于 Transformer 的双向编码器表示”。

它使用 Transformer 的**编码器**，而不是 GPT 的解码器：

~~~text
BERT 的每一层：
输入表示
  -> Multi-Head Self-Attention
  -> 残差 + LayerNorm
  -> Feed Forward
  -> 残差 + LayerNorm
~~~

与 GPT 不同，BERT 的自注意力通常不加因果掩码：每个位置可以同时看它左边和右边的 token。

但这里有一个关键问题：如果输入里所有词都完整可见，模型直接预测某个词就太容易了，因为目标词本身就在输入中。

BERT 的解决办法是：先把一些词遮住，再让模型根据左右上下文预测原来的词。

### 3.2 BERT 的模型规模

论文主要使用两个版本：

| 模型 | 层数 $L$ | 隐藏维度 $H$ | 注意力头数 $A$ | 参数量 |
|---|---:|---:|---:|---:|
| BERT-Base | 12 | 768 | 12 | 约 1.1 亿 |
| BERT-Large | 24 | 1024 | 16 | 约 3.4 亿 |

Base 版本的规模与 GPT-1 接近，但结构不同：BERT 使用编码器，GPT 使用解码器。

### 3.3 BERT 原论文整体结构图

![BERT 原论文 Figure 1](article-assets/bert-figure1.png)

> 图片来源：Devlin 等人，*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*，Figure 1。左侧是预训练阶段，右侧是微调阶段。

这张图最重要的信息是：

~~~text
预训练：BERT + 任务输出头
微调：同一个 BERT + 新的任务输出头
~~~

左侧预训练阶段有两个输出：

- NSP：判断两个句子是否相邻；
- Mask LM：预测被遮住的词。

右侧微调阶段根据任务替换输出头：

- MNLI：句子关系分类；
- NER：每个 token 的实体类别；
- SQuAD：预测答案的起止位置。

模型主体相同，变化的是输入组织和最后的输出层。

---

## 四、BERT 的输入表示

### 4.1 三种嵌入相加

BERT 的输入不是单纯把词 embedding 送入 Transformer，而是把三种 embedding 相加：

$$
E_{input}=E_{token}+E_{segment}+E_{position}
$$

其中：

- $E_{token}$：词或子词 embedding；
- $E_{segment}$：区分句子 A 和句子 B；
- $E_{position}$：位置 embedding。

### 4.2 原论文输入表示图

![BERT 原论文 Figure 2](article-assets/bert-figure2.png)

> 图片来源：Devlin 等人，*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*，Figure 2。

图中输入是：

~~~text
[CLS] my dog is cute [SEP] he likes play ##ing [SEP]
~~~

其中：

- `[CLS]` 放在整个输入序列开头；
- `[SEP]` 用来分隔句子；
- `##ing` 表示 WordPiece 子词切分中的后缀；
- 句子 A 的 segment embedding 是 $E_A$；
- 句子 B 的 segment embedding 是 $E_B$；
- 每个位置加上位置 embedding $E_0,E_1,\ldots$。

最终每个 token 的输入向量是三层 embedding 的逐元素相加。

### 4.3 为什么需要 segment embedding

BERT 经常处理句子对，例如：

~~~text
问题 + 段落
前提 + 假设
句子 A + 句子 B
~~~

仅仅把两句话拼起来，模型不一定知道第二段从哪里开始。Segment embedding 给第一句和第二句不同标记，让模型知道当前 token 属于哪一句。

### 4.4 为什么用 [CLS] 和 [SEP]

`[CLS]` 是一个特殊 token，通常放在序列开头。BERT 把它的最终隐藏状态作为整个序列的聚合表示，用于分类和 NSP 等任务。

`[SEP]` 用来分隔两个句子，也标记序列结束。它帮助模型区分不同字段。

注意，`[CLS]` 的向量并不是天生就代表整句话；它是在预训练和微调过程中学习成为可用的序列表示。

---

## 五、BERT 的两个预训练任务

### 5.1 Masked Language Model，MLM

MLM 的核心是：随机遮住输入中的一些 token，让模型预测它们。

例如原句：

~~~text
my dog is cute
~~~

输入可能变成：

~~~text
my [MASK] is cute
~~~

模型要根据左右上下文预测被遮住的 `dog`。

BERT 随机选择约 15% 的 token 作为预测位置。对被选中的 token，论文使用三种处理：

| 处理方式 | 比例 | 作用 |
|---|---:|---|
| 替换成 `[MASK]` | 80% | 明确告诉模型这里需要预测 |
| 替换成随机 token | 10% | 增加鲁棒性 |
| 保持不变 | 10% | 避免模型只在看到 `[MASK]` 时才学习 |

为什么不是把所有被选中的 token 都替换成 `[MASK]`？

因为下游微调时，输入中通常没有 `[MASK]`。如果预训练时模型只在 `[MASK]` 出现时才学习利用上下文，它可能学不到普通 token 被遮挡或扰动时的表示能力。80/10/10 的设计是在预测难度和训练—微调一致性之间做平衡。

MLM 的关键优势是：预测某个位置时，模型可以同时利用左侧和右侧的上下文，因此比单向语言模型更适合学习双向表示。

### 5.2 Next Sentence Prediction，NSP

NSP 的任务是判断两个句子是否在原文中相邻。

输入形式：

~~~text
[CLS] 句子 A [SEP] 句子 B [SEP]
~~~

模型使用 `[CLS]` 位置的最终表示做二分类：

$$
p(\text{IsNext}\mid A,B)=\operatorname{softmax}(W h_{CLS}+b)
$$

其中：

- 正例：B 是 A 的真实下一句；
- 负例：B 是从语料中随机选择的句子。

NSP 希望模型学习句子之间的关系，例如主题连贯、逻辑顺序和指代关系。

后来研究发现 NSP 的作用有限，有些模型（如 RoBERTa）去掉了 NSP，改用其他预训练目标。但 BERT 原始论文把它作为两个核心预训练任务之一。

### 5.3 BERT 不是传统意义上的双向语言模型

这里需要准确理解“双向”这个词。

GPT 直接建模自回归条件概率：

$$p(x_1,\ldots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_1,\ldots,x_{t-1})$$

每个位置只使用左侧上下文，并可以用这个分解生成整句。

BERT 的自注意力可以看到左右上下文，但它不是像 GPT 那样把整句概率按从左到右分解，也不是对每个位置直接用干净的全部其他 token 计算 $p(x_t\mid x_{-t})$ 并作为生成模型。它使用 MLM：随机选择并遮挡部分位置，让双向 Transformer 在损坏输入上预测被遮挡的原 token，损失只施加在选中的被遮挡位置。

对于单个被遮挡位置，这个任务可以理解为“根据左右上下文填空”；但多个位置同时被遮挡时，输入并不是干净的其余 token，而且 BERT 并不直接给出整句的链式联合概率。它也不是一个可以直接按从左到右生成文本的模型。

因此更准确的说法是：

> BERT 使用双向 Transformer 编码器，并通过掩码语言建模学习双向上下文表示。

---

## 六、BERT 如何用于下游任务

BERT 的微调通常只需要在预训练编码器上增加一个很小的任务头。

### 6.1 句子级分类

使用 `[CLS]` 位置的最终表示：

$$
\hat y=\operatorname{softmax}(W h_{CLS}+b)
$$

适合：

- 情感分类；
- 蕴含判断；
- 句子相似度；
- 垃圾邮件识别。

### 6.2 Token 级分类

对每个位置的隐藏状态接分类层：

$$
\hat y_t=\operatorname{softmax}(W h_t+b)
$$

适合：

- 命名实体识别；
- 词性标注；
- 序列标注。

### 6.3 抽取式问答

给定问题和段落，BERT 预测答案在段落中的起始位置和结束位置：

$$
p_{start}=\operatorname{softmax}(W_s h)
$$

$$
p_{end}=\operatorname{softmax}(W_e h)
$$

这对应图中 SQuAD 的 Start/End Span 输出。

### 6.4 微调与重新设计任务头

BERT 的适配思想是：

~~~text
预训练 BERT 提供通用编码器
        |
任务相关的小输出头
        |
下游任务输出
~~~

与 GPT 一样，BERT 也不需要为每个任务重新设计一个全新的主干网络。不同任务主要通过输入拼接方式和输出头来适配。

---

## 七、GPT 与 BERT 的核心对比

### 7.1 结构对比

| 维度 | GPT-1 | BERT |
|---|---|---|
| Transformer 部分 | Decoder | Encoder |
| 注意力方向 | 因果，只能看左侧 | 双向，通常看左右两侧 |
| 主要预训练目标 | 下一个词预测 | MLM + NSP |
| 输入表示 | token + position | token + segment + position |
| 特殊 token | Start/Extract 等 | `[CLS]`、`[SEP]`、`[MASK]` |
| 擅长任务 | 生成、语言建模 | 理解、分类、问答、标注 |
| 任务适配 | 拼接 token 序列 | `[CLS]`、token 输出或跨度预测 |

### 7.2 为什么 GPT 需要掩码，BERT 不需要因果掩码

GPT 的任务是预测下一个词。预测第 $t$ 个词时，如果模型能看到第 $t$ 个词之后的输入，就相当于提前看到了答案。因此 GPT 必须用因果掩码屏蔽未来。

BERT 的任务是预测被遮住的词。对被遮住的位置，左右两侧的 token 是允许作为上下文的，因此 BERT 不需要因果掩码。

但这不意味着 BERT 可以随意看答案：被遮住的目标 token 本身被替换掉了，模型只能从其他上下文推断它。

### 7.3 生成与理解的差别

GPT 的结构天然适合自回归生成：

$$
p(y_t\mid y_{<t},x)
$$

BERT 的结构天然适合编码和分类：

$$
h=\operatorname{Encoder}(x)
$$

这也是后来两条路线发展的基础：

~~~text
GPT 路线 -> 自回归生成、指令跟随、大语言模型
BERT 路线 -> 双向理解、检索、分类、编码器表示
~~~

不过，实际模型并不是非此即彼。后来的 T5、BART、Encoder-Decoder 模型又把编码器和解码器结合起来，用于文本到文本任务。

### 7.4 预训练目标不同带来的差别

GPT 的下一个词预测使每个位置都可以提供监督信号：序列中的每个词都可能是“下一个词”。

BERT 的 MLM 只对约 15% 的被选中位置计算预测损失，但每个被选中的位置可以利用双向上下文。两种目标各有优势：

- GPT 目标直接对应生成过程；
- BERT 目标更强调上下文编码和语义理解。

---

## 八、两者的局限与后续发展

### 8.1 GPT-1 的局限

- 单向注意力看不到右侧上下文；
- 预训练语料和模型规模仍较小；
- 主要验证的是判别任务微调，生成能力还不是后来的 ChatGPT 式交互；
- 对长文本和多轮对话的支持有限。

### 8.2 BERT 的局限

- MLM 的 `[MASK]` 在真实下游任务中通常不会出现，存在预训练—微调不一致；
- NSP 的收益后来受到质疑；
- 双向编码器不适合直接做自回归生成；
- 输入长度受位置编码和计算成本限制；
- 预训练和微调仍需要较多计算资源。

### 8.3 后续模型

BERT 之后出现了：

- RoBERTa：改进预训练设置，去掉 NSP，使用更大批次和更多数据；
- ALBERT：参数共享和分解，减少参数量；
- DistilBERT：蒸馏得到更小的 BERT；
- ELECTRA：用替换 token 检测代替 MLM；
- T5：把所有任务统一成文本到文本，使用 Encoder-Decoder；
- GPT-2、GPT-3：扩大自回归预训练规模，发展上下文学习。

这些模型不是简单复制 GPT 或 BERT，而是围绕预训练目标、模型结构和数据规模继续演化。

---

## 九、怎样阅读两篇原论文

### 9.1 阅读 GPT-1

1. **Introduction**：为什么先做生成式预训练，再做判别式微调；
2. **Section 2 模型**：Transformer Decoder、masked self-attention；
3. **Section 3 预训练**：下一个词预测目标；
4. **Section 4 微调**：不同任务如何转换成 token 序列；
5. **Figure 1**：把结构图和任务输入变换放在一起看；
6. **实验部分**：关注不同任务上的迁移效果，而不是只看一个总分。

### 9.2 阅读 BERT

1. **Abstract 和 Introduction**：为什么双向编码器适合语言理解；
2. **Section 3 模型**：BERT 的 Transformer 编码器结构；
3. **Figure 1**：预训练和微调共享主体结构；
4. **Figure 2**：token、segment、position 三种 embedding；
5. **MLM 和 NSP**：预训练任务如何设计；
6. **Section 4 微调**：`[CLS]`、token 级输出和 span 输出；
7. **消融实验**：看 MLM、NSP、模型规模等因素的作用。

---

## 十、本篇小结

GPT 和 BERT 代表了预训练语言模型的两种基本路线：

### GPT-1

$$
\text{Decoder}
\rightarrow
\text{因果自注意力}
\rightarrow
\text{预测下一个词}
\rightarrow
\text{生成式预训练}
$$

它从左到右建模文本，适合生成，也通过任务输入改写支持分类和推理。

### BERT

$$
\text{Encoder}
\rightarrow
\text{双向自注意力}
\rightarrow
\text{MLM + NSP}
\rightarrow
\text{双向表示学习}
$$

它通过遮盖词并利用左右上下文预测原词，学习适合理解的通用表示，再通过任务头迁移到下游任务。

两者的共同贡献是：

1. 用大规模无标注文本学习通用语言表示；
2. 用 Transformer 作为统一主干；
3. 用少量任务相关参数适配多种下游任务；
4. 把 NLP 从“每个任务单独设计模型”推向“预训练 + 微调”的范式。

**下一篇**：T5——把多种 NLP 任务统一成文本到文本，以及 Encoder-Decoder 结构如何重新组织预训练与微调。

---

## 参考文献

### 核心论文

1. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving Language Understanding by Generative Pre-Training. GPT-1。
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
3. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

### 后续主线

4. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. GPT-2。
5. Brown, T. B., et al. (2020). Language Models are Few-Shot Learners. *NeurIPS*. GPT-3。[arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
6. Liu, Y., et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
7. Raffel, C., et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. *JMLR*. T5。[arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
8. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*，预训练语言模型章节。[中文在线版](https://zh.d2l.ai/)
