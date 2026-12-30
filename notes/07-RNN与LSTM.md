# RNN 与 LSTM：如何处理长度可变的序列

> 《深度学习由浅入深》系列第七篇，论文主线：Hochreiter 与 Schmidhuber 的 *Long Short-Term Memory*（1997），以及 RNN 和随时间反向传播的相关工作。
>
> 前置知识：MLP、卷积、反向传播、梯度下降、梯度消失和梯度爆炸。到这里我们已经能处理固定大小的图像，但语言、语音、时间序列并不是一张固定尺寸的图片。它们有顺序，长度还会变化。本文从最朴素的循环网络出发，解释为什么需要隐藏状态，为什么训练会困难，以及 LSTM 的门控结构如何缓解长期依赖问题。

## 一、为什么序列数据不能用普通的全连接网络

### 1.1 输入长度会变化

图像分类中，一张图片通常会被缩放成固定的 $224\times224$，然后送入网络。但一句话可能有 5 个词，也可能有 50 个词；一段语音可能是 2 秒，也可能是 20 秒。

如果直接使用 MLP，输入维度在训练前就必须确定。长度不同意味着输入向量维度不同，不能直接套用同一个输入层。

### 1.2 顺序包含信息

考虑两句话：

~~~text
狗 咬 人
人 咬 狗
~~~

它们包含相同的三个词，但顺序不同，意思也不同。一个只把词袋相加的模型无法区分这两句话。

序列模型需要做到：

- 按顺序读取输入；
- 让当前表示依赖于之前看到的内容；
- 能处理长度不同的序列。

### 1.3 滑动窗口只能看局部

一种办法是固定一个窗口，每次只看前几个词：

~~~text
我 昨天 去了 北京 然后 又 去了 上海
        [固定窗口]
~~~

窗口可以捕捉局部短语，但窗口外的信息会被截断。如果句子前半部分决定后半部分的含义，固定窗口就不够。

循环神经网络的想法是：不要每次都重新开始，而是维护一个随输入不断更新的**隐藏状态**，让它承载到目前为止读过的信息。

---

## 二、RNN 的基本结构

### 2.1 一个时刻的计算

在时刻 $t$，输入为 $x_t$，上一时刻的隐藏状态为 $h_{t-1}$。RNN 计算：

$$
h_t=\tanh(W_h h_{t-1}+W_x x_t+b_h)
$$

如果需要输出，可以再计算：

$$
y_t=W_y h_t+b_y
$$

其中：

- $x_t$：第 $t$ 个输入，例如一个词向量或一个时间点的传感器读数；
- $h_t$：读完前 $t$ 个输入后得到的隐藏状态；
- $W_h$：从上一隐藏状态到当前隐藏状态的权重；
- $W_x$：从当前输入到隐藏状态的权重；
- $b_h$：偏置；
- $W_y,b_y$：输出层的参数。

### 2.2 把时间展开

虽然公式中只有一行，但如果按时间展开，它其实是：

~~~text
x1 -> h1 -> y1
        |
x2 -> h2 -> y2
        |
x3 -> h3 -> y3
        |
x4 -> h4 -> y4
~~~

每个时刻都使用同一组 $W_h,W_x,W_y$。这叫**参数共享**：

~~~text
h1 = tanh(W_h h0 + W_x x1 + b)
h2 = tanh(W_h h1 + W_x x2 + b)
h3 = tanh(W_h h2 + W_x x3 + b)
~~~

这意味着 RNN 不需要为每个时间位置单独学习一套参数。无论序列多长，同一套规则反复使用。

### 2.3 隐藏状态到底是什么

可以把 $h_t$ 看成模型在读完第 $t$ 个输入后写下的“摘要”：

~~~text
读完“今天”后：h1 记录当前开头信息
读完“天气”后：h2 结合 h1 和当前输入
读完“很好”后：h3 继续更新摘要
~~~

它不是把所有历史原样保存，而是把历史压缩成一个固定维度的向量。这个压缩过程由当前输入和旧状态共同决定。

### 2.4 三种常见输入输出形式

RNN 可以根据任务改变输出位置：

| 形式 | 例子 | 输出方式 |
|---|---|---|
| 多对一 | 情感分类 | 读完整个句子，用最后的 $h_T$ 分类 |
| 多对多 | 词性标注 | 每个位置输出一个标签 |
| 一对多 | 图像描述生成 | 初始状态生成一串词 |
| 编码器—解码器 | 机器翻译 | 输入序列编码后，逐词生成输出 |

例如情感分类可以写成：

$$
\hat y=\operatorname{softmax}(W_y h_T+b_y)
$$

这里只关心读完最后一个输入之后的隐藏状态。

---

## 三、RNN 是怎样训练的：随时间反向传播

### 3.1 损失函数

假设每个时间位置都有监督标签，那么总损失可以写成各时刻损失之和：

$$
L=\sum_{t=1}^{T}L_t
$$

例如语言模型要预测每个位置的下一个词，就会在每个时刻计算一个交叉熵损失。

如果只在序列末尾做分类，那么只有最后一个 $L_T$ 有监督信号。

### 3.2 为什么需要“随时间”反向传播

普通前馈网络的计算图只有层与层之间的方向；RNN 把同一层沿着时间展开后，计算图中出现了从 $h_T$ 到 $h_{T-1}$、再到 $h_{T-2}$ 的路径。

以两步为例：

$$
h_1=\tanh(W_h h_0+W_x x_1)
$$

$$
h_2=\tanh(W_h h_1+W_x x_2)
$$

如果损失在 $h_2$ 上，那么对 $h_1$ 的梯度会经过 $h_2$ 再传回来。这就是**通过时间反向传播**，简称 BPTT。

### 3.3 连续乘积导致的问题

只看隐藏状态之间的传递，忽略激活函数的简化形式是：

$$
h_t=W_h h_{t-1}+\cdots
$$

那么从时刻 $t$ 往回看，梯度中会出现 $W_h$ 的反复相乘：

$$
\frac{\partial h_t}{\partial h_1}=W_h^{t-1}
$$

真实 RNN 中还有 tanh 的导数，因此每一层传播还会乘上：

$$
\tanh'(z_t)=1-\tanh^2(z_t)
$$

这个导数最大只有 1，且当输入落入饱和区时接近 0。

如果 $W_h$ 的尺度较小，或者 tanh 导数较小，连续相乘会让梯度迅速变小：

$$
\text{梯度消失}
$$

如果 $W_h$ 的尺度较大，连续相乘又会让梯度迅速变大：

$$
\text{梯度爆炸}
$$

这就是 RNN 难以学习长期依赖的数学原因：很早的输入对很晚输出的影响，需要经过很多次乘法传递。

### 3.4 梯度消失与长期依赖

考虑一句话：

~~~text
我 出生 在 中国 ， 但是 长大 在 美国 ， 现在 我 说 的 主要 语言 是 ...
~~~

如果模型要预测最后这个词，它可能需要回忆较早出现的“中国”或“美国”。但当时间距离很长时，早期输入 $x_1$ 对最后隐藏状态 $h_T$ 的梯度可能已经非常小，模型很难从错误中知道早期信息应该如何影响结果。

注意，隐藏状态仍然可能“记住”一些信息；问题是**通过梯度训练时，模型很难知道该怎样修正很早的输入**。

### 3.5 梯度裁剪

梯度爆炸相对容易处理。设梯度为 $g$，设置阈值 $\theta$：

$$
g\leftarrow g\cdot\min\left(1,\frac{\theta}{\|g\|}\right)
$$

它不改变梯度方向，只在梯度范数超过阈值时按比例缩小。

梯度消失则更难。梯度裁剪可以防止爆炸，却不能把已经消失的梯度“找回来”。因此需要改变结构，让信息可以更直接地跨时间传递。LSTM 就是这样一个结构。

---

## 四、LSTM：给信息流加上门

### 4.1 RNN 的问题在哪里

在普通 RNN 中：

$$
h_t=\tanh(W_h h_{t-1}+W_x x_t+b)
$$

每一时刻的隐藏状态都被一个非线性函数重新计算。旧信息要想保留到很久以后，必须连续经过很多次矩阵乘法和 tanh。

LSTM 的思路是增加一条更稳定的**细胞状态** $C_t$，让信息可以沿着一条相对直接的路径向前传递，并用门控制什么时候写入、忘记和输出。

### 4.2 LSTM 的三个门

标准现代 LSTM 在每个时刻计算三个门：

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

其中 $[h_{t-1},x_t]$ 表示把上一时刻的隐藏状态和当前输入拼接起来。

- $f_t$：**遗忘门**，控制旧的细胞状态保留多少；
- $i_t$：**输入门**，控制当前候选信息写入多少；
- $o_t$：**输出门**，控制当前细胞状态有多少暴露到隐藏状态。

### 4.3 候选记忆和细胞状态

当前输入的候选信息为：

$$
\tilde C_t=\tanh(W_C[h_{t-1},x_t]+b_C)
$$

然后更新细胞状态：

$$
C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t
$$

其中 $\odot$ 表示逐元素相乘。

最后计算隐藏状态：

$$
h_t=o_t\odot\tanh(C_t)
$$

### 4.4 为什么细胞状态更适合保存长期信息

看更新公式：

$$
C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t
$$

它包含一条近似恒等的路径：如果遗忘门 $f_t\approx1$，输入门 $i_t\approx0$，那么：

$$
C_t\approx C_{t-1}
$$

旧记忆可以沿着时间方向直接保留，不需要每一步都经过同一个矩阵乘法和 tanh 的反复压缩。这与 ResNet 中 $y=x+F(x)$ 的思想有相似之处：保留一条直接路径，再学习小的修改。

当然，LSTM 不是严格恒等映射，因为 $f_t$ 和 $i_t$ 都是根据输入学出来的，并且可能随训练变化。但它提供了比普通 RNN 更适合学习长期依赖的结构。

### 4.5 三个门分别像什么

可以用阅读笔记来类比：

~~~text
细胞状态 = 长期笔记
遗忘门   = 哪些旧内容要划掉
输入门   = 哪些新内容要写进去
候选记忆 = 当前想写的新内容
输出门   = 当前要从笔记中读出哪些内容
~~~

这里的类比只是直觉，不是精确机制。数学上三个门都是向量，每个维度可以独立地打开或关闭。

### 4.6 一个简单的数值例子

为了只看门控的作用，假设每个门都是标量：

$$
f_t=0.9,\qquad i_t=0.2,\qquad C_{t-1}=4,\qquad \tilde C_t=1
$$

那么：

$$
C_t=0.9\times4+0.2\times1=3.6+0.2=3.8
$$

这说明旧记忆大部分保留，只写入少量新信息。

如果：

$$
f_t=0.1,\qquad i_t=0.8
$$

则：

$$
C_t=0.1\times4+0.8\times1=0.4+0.8=1.2
$$

旧记忆被大量清除，新信息占主导。

这就是门控的直觉：不是简单地把所有新信息覆盖旧信息，也不是无条件保留所有历史，而是让模型自己学习每一步应该保留、写入和输出多少。

### 4.7 为什么用 sigmoid 和 tanh

- 门使用 sigmoid，输出范围是 $(0,1)$，可以解释成“保留比例”；
- 候选记忆和细胞状态经过 tanh，数值范围在 $(-1,1)$ 之间，便于控制数值尺度；
- 逐元素相乘让每个隐藏维度可以独立控制。

如果门一直输出 0，信息就被阻断；如果一直输出 1，信息基本通过。模型通过训练学习什么时候使用哪种行为。

### 4.8 原论文与现代 LSTM 的区别

Hochreiter 和 Schmidhuber 在 1997 年提出 LSTM 时，核心是引入细胞状态和门控，解决 RNN 的长期依赖问题。现代常见的 LSTM 版本通常包含遗忘门，而遗忘门是由 Gers 等人在后续工作中明确加入并推广的。

因此，学习 LSTM 时看到的标准四门公式，已经是对原始思想的发展版本。理解这一点有助于阅读老论文，而不会把现代实现中的每个细节都误认为 1997 年原文已有的内容。

---

## 五、LSTM 相比 RNN 改变了什么

### 5.1 不是完全消除梯度问题

LSTM 的细胞状态提供了更直接的时间路径，因此通常比普通 RNN 更容易学习较长依赖。但它并没有从数学上保证梯度永远不消失或爆炸。

原因包括：

- 门控仍由 sigmoid 产生，梯度会经过这些门的导数；
- 输入、输出和候选记忆仍然经过非线性函数；
- 序列非常长、数据不足或初始化不当时，LSTM 仍可能训练困难。

更准确的说法是：**LSTM 缓解了长期依赖问题，而不是彻底消灭了它。**

### 5.2 LSTM 与 RNN 的对比

| 特性 | 普通 RNN | LSTM |
|---|---|---|
| 状态 | 只有隐藏状态 $h_t$ | 细胞状态 $C_t$ + 隐藏状态 $h_t$ |
| 历史保留 | 反复经过非线性变换 | 通过门控控制细胞状态 |
| 参数 | 较少 | 较多 |
| 训练稳定性 | 长序列较难 | 通常更稳定 |
| 计算速度 | 较快 | 门更多，较慢 |
| 长距离依赖 | 容易消失 | 较好，但仍有限 |

### 5.3 GRU：更简洁的门控版本

GRU（Gated Recurrent Unit）是 LSTM 的简化变体。它通常只有两个门：

$$
z_t=\sigma(W_z[h_{t-1},x_t])
$$

$$
r_t=\sigma(W_r[h_{t-1},x_t])
$$

候选状态：

$$
\tilde h_t=\tanh(W_h[r_t\odot h_{t-1},x_t])
$$

更新：

$$
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t
$$

其中 $z_t$ 是更新门，$r_t$ 是重置门。GRU 用更少的门和更少的参数，获得了与 LSTM 相近的很多实用效果。

### 5.4 双向 RNN 和双向 LSTM

单向 RNN 只能看到过去。对于分类、命名实体识别等任务，如果整个输入序列已经给定，可以同时从两个方向读：

~~~text
正向：x1 -> x2 -> x3 -> ... -> xT
反向：xT -> xT-1 -> ... -> x1
~~~

每个位置的表示可以拼接正向和反向隐藏状态：

$$
h_t=[\overrightarrow h_t;\overleftarrow h_t]
$$

这能利用当前位置前后的上下文。但语言模型或文本生成不能使用“未来”的词作为输入，否则训练时相当于泄露答案。

---

## 六、RNN/LSTM 的实际使用方式

### 6.1 序列分类

输入一个序列，最后输出一个类别：

~~~text
评论词序列 -> LSTM -> 最后一个隐藏状态 -> 分类器
~~~

也可以用所有时间步隐藏状态的平均值：

$$
\bar h=\frac1T\sum_{t=1}^{T}h_t
$$

再送入分类器。对长序列来说，平均池化有时比只取最后一个状态更稳定。

### 6.2 序列标注

输入一个词序列，每个位置输出一个标签：

~~~text
我  爱  北京
代词 动词 地名
~~~

每个时刻的 $h_t$ 都连接一个分类头。

### 6.3 语言模型

根据前 $t$ 个词预测下一个词：

$$
p(w_{t+1}\mid w_1,\ldots,w_t)=\operatorname{softmax}(W_yh_t+b_y)
$$

这种模型可以通过采样生成文本。不过普通 RNN/LSTM 的生成质量受限于隐藏状态容量和训练方法，后来被 Transformer 等模型大幅改进。

### 6.4 编码器—解码器

如果输入和输出都是变长序列，例如机器翻译，可以用一个 RNN 把输入编码成最终状态，再用另一个 RNN 解码：

~~~text
输入句子 -> 编码器 -> 最终状态 -> 解码器 -> 输出句子
~~~

这个结构的问题是：整个输入被压缩成一个固定长度向量。句子越长，信息越容易被挤掉。下一篇的 Seq2Seq 会先讲这个问题，再讲 Attention 如何让解码器直接查看输入的各个位置。

---

## 七、RNN/LSTM 的局限

### 7.1 顺序计算难以并行

RNN 在时刻 $t$ 必须等待 $h_{t-1}$ 算完：

$$
h_t=f(h_{t-1},x_t)
$$

因此时间维度上的计算是串行的。序列越长，训练越慢，GPU 的并行优势越难发挥。

### 7.2 隐藏状态是固定长度的瓶颈

无论输入是 5 个词还是 500 个词，RNN 最终都必须把它们压缩到一个固定维度的隐藏状态。信息容量有限，长序列中某些细节可能被覆盖。

### 7.3 长距离依赖仍难

LSTM 比 RNN 更适合长序列，但并不意味着可以可靠地记住任意远的依赖。实际任务中，通常需要：

- 控制序列长度；
- 使用双向结构（如果任务允许）；
- 使用注意力机制；
- 或改用 Transformer。

### 7.4 训练成本

LSTM 每个时间步有多个门，参数和计算量都高于简单 RNN。层数增加、序列变长时，显存和时间成本都会明显增加。

---

## 八、用 PyTorch 使用 LSTM

PyTorch 的 `nn.LSTM` 输入默认形状是：

$$
[\text{batch},\text{seq\_len},\text{input\_size}]
$$

隐藏状态形状是：

$$
[\text{num\_layers},\text{batch},\text{hidden\_size}]
$$

### 8.1 一个简单的 LSTM

~~~python
import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: [batch, seq_len, input_size]
        output, (h_n, c_n) = self.lstm(x)
        # output: [batch, seq_len, hidden_size]
        # h_n: [num_layers, batch, hidden_size]
        last_hidden = output[:, -1, :]
        return self.fc(last_hidden)
~~~

其中：

- `output` 保存每个时间位置的隐藏状态；
- `h_n` 是最后一个时间位置的隐藏状态；
- `c_n` 是最后一个时间位置的细胞状态；
- `batch_first=True` 使输入采用 `[batch, seq_len, feature]` 顺序。

### 8.2 检查形状

~~~python
batch = 4
seq_len = 10
input_size = 32
hidden_size = 64
num_classes = 3

model = LSTMClassifier(input_size, hidden_size, num_classes)
x = torch.randn(batch, seq_len, input_size)
logits = model(x)
print(logits.shape)  # [4, 3]
~~~

### 8.3 手动传入隐藏状态

LSTM 可以显式传入初始状态：

~~~python
h0 = torch.zeros(1, batch, hidden_size)
c0 = torch.zeros(1, batch, hidden_size)
output, (h_n, c_n) = model.lstm(x, (h0, c0))
~~~

如果任务需要把一个序列的状态传给另一个序列，或者在编码器—解码器之间传递隐藏状态，就需要手动管理 `(h, c)`。

### 8.4 训练循环

~~~python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for x, y in train_loader:
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
~~~

注意这里调用了梯度裁剪。即使使用 LSTM，长序列训练时仍然建议监控梯度范数并裁剪梯度。

---

## 九、读原始 LSTM 论文时要注意什么

1997 年 LSTM 论文的核心问题不是“怎样更快”，而是“怎样让网络保留长期信息”。建议关注：

1. 为什么普通 RNN 的误差流在长时间传播中衰减；
2. 细胞状态为什么能提供更直接的信息路径；
3. 输入门、输出门和遗忘门如何控制状态；
4. 训练时梯度经过门控结构会怎样变化；
5. 论文中的实验任务与今天 NLP 任务有什么不同。

需要特别留意：现代 LSTM 公式通常包含遗忘门，而 1997 年原始 LSTM 的结构与后来加入遗忘门的版本并不完全相同。论文阅读时最好同时对照原始论文和现代教材，不要把现代简化公式直接当成历史原文。

---

## 十、本篇小结

把全文压缩成一条逻辑链：

1. 序列数据的长度可变，顺序也有意义，固定大小的 MLP 不适合直接处理；
2. RNN 用隐藏状态保存历史，并在时间上共享参数；
3. RNN 的训练使用 BPTT，梯度需要沿时间反复相乘；
4. 这容易造成梯度消失或梯度爆炸，难以学习长期依赖；
5. 梯度裁剪可以缓解爆炸，但不能解决信息路径太长的问题；
6. LSTM 引入细胞状态和输入、遗忘、输出门；
7. 细胞状态提供更直接的时间路径，使信息可以按需保留、写入和读出；
8. LSTM 仍然不是无限的记忆，也仍然存在训练和容量限制；
9. 对需要同时利用前后上下文的任务，可以使用双向 RNN/LSTM；
10. 对更长距离的依赖，后来的 Attention 和 Transformer 提供了另一条路径。

一句话概括：

> RNN 通过“读一个、更新一次”来处理序列；LSTM 则给这条更新路径加上门，让模型学习保留什么、忘记什么、输出什么。

**下一篇**：Seq2Seq——如何把一个长度可变的输入序列映射成另一个长度可变的输出序列，以及为什么固定长度的编码状态会成为瓶颈。

---

## 参考文献

### 核心论文

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to Forget: Continual Prediction with LSTM. *Neural Computation*, 12(10), 2451–2471.
3. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. *EMNLP*. [arXiv:1406.1078](https://arxiv.org/abs/1406.1078)
4. Greff, K., Srivastava, R. K., Koutník, J., Steunebrink, B. R., & Schmidhuber, J. (2017). LSTM: A Search Space Odyssey. *IEEE Transactions on Neural Networks and Learning Systems*. [arXiv:1503.04069](https://arxiv.org/abs/1503.04069)

### 后续主线

5. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning with Neural Networks. *NeurIPS*. [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
6. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
7. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
8. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press，第 10 章 Sequence Modeling。
9. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*，循环神经网络与 LSTM 章节。[中文在线版](https://zh.d2l.ai/)
