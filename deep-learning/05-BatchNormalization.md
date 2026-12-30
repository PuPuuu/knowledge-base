# Batch Normalization：归一化怎样改变深层网络的训练过程

> 《深度学习由浅入深》系列第五篇，核心论文：Sergey Ioffe 与 Christian Szegedy 的 *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*（ICML 2015）。
>
> 前置知识：线性层、卷积、ReLU、梯度下降、学习率、权重衰减和反向传播。到这里我们已经知道，深层网络难训的基本症状包括：梯度变小、不同层更新速度不同、学习率不敢开大，以及训练过程对初始化和数据分布非常敏感。Batch Normalization，简称 BN，试图在训练过程中动态控制系统内部激活值的分布，使网络更容易优化。

## 一、为什么要给网络内部加归一化

### 1.1 输入标准化只解决了第一层

第一篇讲过，输入特征的尺度不同会让损失曲面变得很狭长，梯度下降很难选一个合适的学习率。例如：

$$
x_{面积}\in[50,200],\qquad x_{房龄}\in[0,30]
$$

面积数值大，房龄数值小。如果直接输入模型，面积对应的梯度可能远大于房龄的梯度。输入标准化可以缓解这个问题：

$$
x'=\frac{x-\mu}{\sigma}
$$

但输入标准化只在网络入口发生。经过第一层以后，激活值又会被权重和偏置改变。到了第二、第三层，激活的均值和方差仍然可能：

- 随着训练不断变化；
- 在不同通道之间差异很大；
- 随着层数增加逐渐漂移；
- 使 ReLU、sigmoid、tanh 落入不理想的工作区。

因此，问题不只是“原始输入有没有标准化”，而是“网络内部的中间表示是否也保持了较好的尺度”。

### 1.2 内部表示漂移的直觉

假设某个隐藏层本来学习了一个判断：

~~~text
特征 A 的数值较大
=> 倾向于预测类别 1
~~~

上一层的权重更新后，特征 A 的整体尺度发生了变化：

~~~text
之前：  0.1  0.2  0.3  0.4
之后： -1.0  0.0  1.0  2.0
~~~

如果下一层仍然按照原来的阈值工作，它需要重新适应这种变化。每一层都在更新参数，而这种变化又会传递到后面所有层。

原始 BN 论文把这种现象称为**内部协变量偏移**，即内部层的输入分布会随着之前层参数的更新而发生变化。论文希望通过归一化，让每一层看到更稳定、尺度更合适的输入分布，从而允许更大的学习率和更快的训练。

### 1.3 一个必要的澄清

“内部协变量偏移”是论文提出的原始动机，但不能把它当成 BN 全部作用的唯一解释。后来一些研究指出：

- BN 并不总是显著缩小内部激活分布之间的分布差异；
- 它的效果也可能来自更直接的优化性质；
- 例如缩小尺度依赖、让损失曲面更平滑、稳定单步更新。

对初学者来说，可以先把 BN 理解成：

> 在每个训练步骤中，让不同特征通道的数值保持相近的尺度，并把这种归一化操作纳入网络计算图，让梯度反向传播时一起考虑它的影响。

这样既保留了论文的动机，也避免把“内部协变量偏移”当成已经完整解决的物理定律。

---

## 二、普通标准化与 Batch 归一化的区别

### 2.1 普通标准化

假设一个特征向量有 $n$ 个样本值：

$$
x_1,x_2,\ldots,x_n
$$

先求均值：

$$
\mu=\frac1n\sum_{i=1}^{n}x_i
$$

再求方差：

$$
\sigma^2=\frac1n\sum_{i=1}^{n}(x_i-\mu)^2
$$

标准化：

$$
\hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

其中 $\epsilon$ 是一个很小的数，防止分母为 0。经过这个操作，近似有均值 0、方差 1。

### 2.2 BN 不是把整个 batch 变成零均值

初学者最容易把 BN 理解成“把一层输出标准化一下”。对全连接层来说，它还相对直观；但到了卷积层，BN 的统计方式有一个非常重要的维度区别。

对于全连接层，一个通道对应一个标量特征。对于卷积层，一个通道对应一张 $H\times W$ 的特征图。BN 通常不是对单张图片内部的像素做归一化，而是对：

- 一个 mini-batch 中所有图片；
- 同一通道；
- 所有空间位置

一起计算均值和方差。也就是，一个通道可能包含 $B\times H\times W$ 个数值，BN 将这些数值汇总成一个均值和方差，再对整个通道应用同一组归一化参数。

这与普通“对每个样本单独标准化”的 LayerNorm 不同。

---

## 三、BN 的标准公式

### 3.1 前向公式

对一个通道的一批激活值 $x_i$，BN 首先计算：

$$
\mu_{\mathcal B} = \frac1m \sum_{i=1}^{m}x_i
$$

$$
\sigma_{\mathcal B}^2 = \frac1m \sum_{i=1}^{m}(x_i-\mu_{\mathcal B})^2
$$

这里 $m$ 是该通道参与统计的数值数量。对全连接层而言，它通常是 batch size；对卷积层而言，它通常是 $m=B\times H\times W$。

归一化：

$$
\hat x_i = \frac{x_i-\mu_{\mathcal B}}{\sqrt{\sigma_{\mathcal B}^2+\epsilon}}
$$

最后再做一次可学习的仿射变换：

$$
y_i=\gamma\hat x_i+\beta
$$

其中 $\gamma$ 是可学习的缩放参数，$\beta$ 是可学习的平移参数；它们都是每个通道一组，而不是每个像素一组。完整公式可以记为：

$$
y_i=\gamma\frac{x_i-\mu_{\mathcal B}}{\sqrt{\sigma_{\mathcal B}^2+\epsilon}}+\beta
$$

### 3.2 为什么标准化之后还要加 $\gamma,\beta$

如果只做标准化，模型会被强制要求每个通道的均值和方差固定。这可能限制表达能力。例如某个通道的方差大一点，可能更有利于区分不同输入；某个通道的均值偏一点，也可能更适合后续分类器。

因此 BN 增加两个可学习参数：如果模型需要放大一个通道，可以把 $\gamma$ 学大；如果模型需要把均值移到一个新的位置，可以把 $\beta$ 学成非零。

从功能上看，BN 是一个“先标准化，再允许网络学习如何恢复尺度”的变换。当 $\gamma=\sigma_{\mathcal B}$、$\beta=\mu_{\mathcal B}$ 时，理论上可以还原原始的尺度关系。当然，训练中 $\gamma,\beta$ 并没有义务保持这个值，它们会根据任务优化。

### 3.3 一个手算例子

假设一个通道有 4 个激活：$[2,4,6,8]$。均值：

$$
\mu=\frac{2+4+6+8}{4}=5
$$

方差：

$$
\sigma^2=\frac{9+1+1+9}{4}=5
$$

忽略 $\epsilon$，归一化后：

$$
\hat x=\left[\frac{-3}{\sqrt5},\frac{-1}{\sqrt5},\frac{1}{\sqrt5},\frac{3}{\sqrt5}\right]\approx[-1.34,-0.45,0.45,1.34]
$$

如果 $\gamma=2$、$\beta=10$，输出 $y=2\hat x+10$ 约为 $[7.32,9.10,10.90,12.68]$。这说明 BN 的结果均值为 $\beta$，尺度约由 $\gamma$ 控制，后续层看到的不是被永久抹平的标准化值，而是模型可学习的表示。

---

## 四、BN 放在网络的哪个位置

### 4.1 常见顺序：卷积、BN、激活

现代 CNN 中常见结构是：

~~~text
卷积 -> BatchNorm -> ReLU -> 下一层
~~~

这与原始论文中“对线性层输出做归一化”的方式一致。对线性层 $z=Wx+b$：

$$
h=\operatorname{ReLU}(BN(Wx))
$$

### 4.2 为什么可以把线性层自己的偏置省略

B​​N 对每个特征计算：

$$
\mu_{\mathcal B}=\mu_{Wx}+b
$$

因为所有样本都加同一个 $b$，它会同时出现在分子和均值中，结果是：

$$
z-\mu_{\mathcal B}=(Wx+b)-(\mu_{Wx}+b)=Wx-\mu_{Wx}
$$

所以线性层的偏置 $b$ 会被 BN 的均值消除。之后 BN 自己有一个可学习的 $\beta$，可以承担平移作用。因此带 BN 的卷积或线性层常用 `bias=False`。这不是因为偏置在数学上必须有，而是因为紧接着的 BN 已经吸收了它的作用。

---

## 五、BN 怎样影响反向传播

### 5.1 一个简化公式

假设忽略 $\gamma,\beta$，只看：

$$
\hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

BN 不是简单的固定变换。均值和方差都从同一个 batch 中计算，所以反向传播时，$\mu$ 和 $\sigma^2$ 也依赖所有 $x_i$。如果只看一个样本，$y_i$ 会受自己的 $x_i$、同 batch 其他样本 $x_j$ 以及 batch 均值和方差共同影响。

对于主要梯度项，可以得到 $\frac{\partial \mathcal L}{\partial \hat x_i}=\gamma\frac{\partial \mathcal L}{\partial y_i}$，而通过 $\mu$、$\sigma$ 的项会把同一个 batch 中其他位置的梯度也汇入。一个常用的简化分析得到：

$$
\frac{\partial \hat x_i}{\partial x_j}=\frac1{\sqrt{\sigma^2+\epsilon}}\left(\delta_{ij}-\frac1m-\frac{\hat x_i\hat x_j}{m}\right)
$$

其中 $\delta_{ij}$ 是 Kronecker delta。第一项表示对自身的直接影响，后面两项来自均值和方差的依赖。

### 5.2 这有什么意义

从公式看，BN 让梯度包含当前样本自己的贡献、batch 中其他样本的统计量所导致的修正，以及与均值和方差相关的全局项。训练 batch 通过 BN 的统计量耦合在一起。

在实际优化中，这种耦合可以帮助激活尺度不再随意膨胀、抑制某一层数值过大导致的梯度无限放大、降低模型对输入尺度的敏感度、支持更大的学习率，并减少对精确初始化的依赖。但不能把 BN 简单理解为“所有梯度都被缩放到相同大小”。

### 5.3 BN 与学习率

在没有 BN 的深层网络中，学习率太小会收敛慢，太大可能梯度爆炸。BN 让不同层的有效尺度更稳定，因此可以更积极地增大学习率。论文报告，使用 BN 时可以在更高学习率下稳定训练，并且达到相同的验证准确率所需训练步数更少。

不过，这并不意味着有 BN 后学习率可以无限增大。学习率过大仍然可能发散。BN 只是扩张了可工作的优化空间，并没有取消超参数。

---

## 六、训练阶段：用当前 mini-batch 统计量

训练时，每个 batch 都会重新计算 $\mu_{\mathcal B}$、$\sigma_{\mathcal B}^2$：

~~~text
batch 中的特征图 -> 计算每个通道的均值和方差 -> 标准化 -> γ 缩放 + β 平移 -> ReLU 或下一层
~~~

因此，同一个样本如果和不同的其他样本组成 batch，它的 BN 输出可能略有不同，因为 batch 统计量不同。这是训练阶段 BN 的一个特点：

> BN 是一个带有 batch 统计依赖的层。

这也是为什么 BN 对 batch size 比较敏感：batch 太小，均值和方差的估计噪声大；batch 太大，统计量更稳定，但显存和通信成本高；某些任务中 batch 太小，BN 的训练效果会变差。

---

## 七、推理阶段：为什么不能用测试 batch 的统计量

### 7.1 问题

假设测试时输入一张图片，不能为了判断它而假定“我把它和其他测试图片放在一起，然后用整个测试 batch 的均值标准化”。这个做法会带来两个问题：单个测试样本无法组成有代表性的 batch；测试结果不应该依赖同批出现的其他测试样本。

例如同一个输入图片，如果和一组偏亮的图片放一起，或者和一组偏暗的图片放一起，使用 batch 统计量的结果是不同的。这不符合我们希望模型对单张输入做出稳定预测的要求。

### 7.2 解决办法：运行时均值和方差

训练时，BN 不仅计算当前 batch 的均值和方差，还会维护两个**运行统计量** $\mu_{\text{running}}$ 和 $\sigma^2_{\text{running}}$。它们通常是所有训练 batch 统计量的指数移动平均：

$$
\mu_{\text{running}}\leftarrow\alpha\mu_{\text{running}}+(1-\alpha)\mu_{\mathcal B}
$$

$$
\sigma^2_{\text{running}}\leftarrow\alpha\sigma^2_{\text{running}}+(1-\alpha)\sigma^2_{\mathcal B}
$$

其中 $\alpha$ 是 momentum；在 PyTorch 中，它与优化器 Momentum 是两个不同概念，不同框架对 momentum 的定义符号可能不同。推理时用运行统计量替代当前 batch 统计量：

$$
y=\gamma\frac{x-\mu_{\text{running}}}{\sqrt{\sigma^2_{\text{running}}+\epsilon}}+\beta
$$

### 7.3 推理阶段的 BN 其实是固定的仿射变换

把推理公式改写：

$$
y=\frac{\gamma}{\sqrt{\sigma_{\text{running}}^2+\epsilon}}x+\left(\beta-\frac{\gamma\mu_{\text{running}}}{\sqrt{\sigma_{\text{running}}^2+\epsilon}}\right)
$$

它可以等价地看作 $y=ax+b'$。因此，推理时 BN 可以合并到前一层或后一层的线性计算中，不再需要动态计算 batch 均值方差。

| 阶段 | 均值和方差来源 | 是否依赖当前 batch | 是否更新统计量 |
|---|---|---|---|
| 训练 | 当前 batch | 是 | 是 |
| 推理 | 运行统计量 | 否 | 否 |

---

## 八、卷积网络中的 BN 要特别注意通道顺序

### 8.1 全连接层 BN

对全连接层输出 $X\in\mathbb R^{B\times C}$，BN 对每个通道 $c$ 在 batch 维度上统计：

$$
\mu_c=\frac1B\sum_{i=1}^{B}X_{i,c}
$$

归一化后还是 $B\times C$，每个通道只有一组 $\gamma_c,\beta_c$。

### 8.2 卷积层 BN

卷积输出通常是 $X\in\mathbb R^{B\times C\times H\times W}$。BN 对每个通道 $c$ 在 $B\times H\times W$ 个位置上统计：

$$
\mu_c=\frac1{BHW}\sum_{b=1}^{B}\sum_{h=1}^{H}\sum_{w=1}^{W}X_{b,c,h,w}
$$

所以每个通道对应一组 $\gamma_c,\beta_c$，而不是为每张图、每个空间位置学习一组参数。

### 8.3 为什么不要把 BN 当作每张图片的标准化

如果对每张图片单独统计空间像素：

$$
\mu_{b,c}=\frac1{HW}\sum_{h,w}X_{b,c,h,w}
$$

那就变成了更接近 Instance Normalization 的做法，而不是 Batch Normalization。两者名字都带 Normalization，但统计维度不同：

| 方法 | 统计范围 |
|---|---|
| BatchNorm | batch 内、跨样本；卷积还跨空间位置 |
| InstanceNorm | 单个样本、单个通道、空间位置内 |
| LayerNorm | 单个样本，通常跨特征或通道 |

理解这个统计维度，是区分各种 Normalization 的关键。

---

## 九、原始论文中的几个结论

### 9.1 更快训练

论文指出，BN 使得可以使用更大的学习率、训练达到相同准确率所需步数减少、对某些深层网络的训练更稳定。作者把 BN 放进 Inception 等网络进行实验，报告训练速度和最终精度都有改善。

### 9.2 BN 不只是“输入归一化”

论文的贡献在于让归一化发生在网络内部，并且作为计算图的一部分参与训练。与只对输入做一次标准化不同，BN 会持续调整网络中间表示的尺度。

### 9.3 对初始化的作用

在较深网络中，权重初始化尺度会影响信号是否过大或过小。BN 让层间尺度的控制更稳定，因此减少了对精确初始化的一部分依赖。这不意味着 BN 之后初始化完全不重要，只是它的作用从“必须特别精确”变成“仍要合理，但更容易容忍”。

### 9.4 BN 对 Dropout 的影响

当网络使用 BN 时，训练动态与普通 Dropout 的配合会改变。一些实现会调整 Dropout 的位置或概率，因为 BN 已经改变了激活统计，Dropout 会进一步引入随机缩放。现代网络中常见的是 `Conv -> BN -> ReLU`，Dropout 更多地放在全连接或 Transformer 的特定位置，而不是所有卷积层后都机械地加。

---

## 十、BN 为什么有效：几种不同层次的理解

### 10.1 论文原解释：减少内部协变量偏移

每一层输入分布随着前层参数变化而变化，会使后层不断重新适应。BN 将每层输出拉回相对稳定的均值和方差，使后层更容易优化。这是论文标题和主要叙事中的解释。

### 10.2 现代优化视角：改变损失曲面

一些后续分析认为，BN 可以通过减少输出对权重的尺度依赖、使梯度更平滑、控制不同层的有效学习率来改善优化。它不一定要“消除所有分布变化”。更准确的说法是：

> BN 改变了参数化方式和优化地形，使深层网络更容易被梯度方法训练。

### 10.3 BN 与正则化

BN 常被认为带有一定正则化效果，因为 batch 统计量会给每个样本引入噪声。这种噪声可能帮助模型避免过度依赖特定数值模式。但 BN 不是替代权重衰减、数据增强或 Dropout 的正则化方法；在高精度场景中，BN 与单独的 Dropout 叠加时，效果也不能简单相加。

---

## 十一、BN 的局限

### 11.1 BN 依赖 batch size

BN 的均值和方差来自 batch。小 batch 时统计量噪声大、训练可能不稳定；在目标检测、分割等每张图有很多空间位置的任务中，使用方式要注意。对卷积 BN，因为统计范围包含 $H\times W$，即使 batch 较小，空间位置也可提供更多样本值；但这些值彼此相关，不能当作完全独立样本。

### 11.2 训练和推理必须切换模式

~~~python
model.train()
# 使用当前 batch 统计量，并更新 running statistics
model.eval()
# 使用 running statistics，不更新统计量
~~~

如果忘记切换到 eval，推理结果会受 batch 组成影响，并可能和训练统计不一致。

### 11.3 BN 不适合所有结构

BN 依赖 batch 维度，在 RNN 的序列长度维度、自回归语言模型、小 batch 场景、批大小随任务变化的场景中，可能不如 LayerNorm 或 RMSNorm 自然。Transformer 通常使用 LayerNorm，原因之一就是它不依赖 batch 统计量，并且更适合序列模型。

### 11.4 BN 不是 ResNet 的替代品

BN 改善的是训练稳定性和尺度控制，但它没有从网络结构上保证 $\text{深层函数}=\text{浅层函数}+\text{小修正}$。它不能让任意深度的网络都自动保留恒等映射路径。更深的网络仍然可能遇到退化问题，因此后续 ResNet 引入残差连接。

---

## 十二、现代的 Normalization 家族

| 方法 | 统计在哪 |
|---|---|
| BatchNorm | 跨 batch；卷积时还跨 $H,W$ |
| LayerNorm | 单个样本内的特征维度 |
| InstanceNorm | 单个样本、单个通道、空间维度 |
| GroupNorm | 将一个样本的通道分组统计 |
| RMSNorm | 只归一化均方根，通常用于 Transformer |

理解这些方法不需要先背名称，而要问两个问题：均值和方差沿哪些维度计算？是否依赖 batch 中其他样本？BN 的答案是：对每个通道跨 batch（以及卷积的空间位置）计算；训练时依赖 batch，推理时使用运行统计量。

---

## 十三、用 PyTorch 实现并观察 BN

~~~python
import torch
import torch.nn as nn

bn = nn.BatchNorm2d(64)
x = torch.randn(8, 64, 28, 28)
bn.train()
y = bn(x)
print(x.shape)
print(y.shape)
print(bn.running_mean.shape)
print(bn.running_var.shape)
~~~

输出形状仍是 $[8,64,28,28]$，因为 BN 不改变张量形状。对于 $C=64$，BN 有 64 个 $\gamma$、64 个 $\beta$、64 个 running mean、64 个 running variance。其中只有 $\gamma$、$\beta$ 是可训练参数，运行统计量是 buffer，不通过梯度更新，而是通过移动平均更新。

### 13.1 训练模式

`bn.train()` 使用当前 batch 的 $[8,28,28]$ 个数值估计每个通道的一阶、二阶统计量，并更新 running statistics。

### 13.2 推理模式

`bn.eval()` 使用训练期间积累的 $\mu_{\text{running}}$、$\sigma^2_{\text{running}}$，不会再根据测试 batch 的内容重新计算统计量。训练循环要记得：

~~~python
model.train()
for x, y in train_loader:
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()

model.eval()
# 验证和测试时关闭梯度并使用 running statistics
~~~

### 13.3 把 BN 看作固定仿射变换

推理阶段，如果忽略数值误差，BN 可以写为 $y=a_cx+b_c$，其中每个通道 $c$ 的 $a_c$、$b_c$ 是固定常数。因此，部署时可以把 BN 数学上折叠进前一层卷积或线性层，减少推理开销。许多推理优化框架会做这种计算图变换。

---

## 十四、一个完整的小网络

~~~python
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)
~~~

这里每个卷积后面立刻接 BN，再接 ReLU。卷积的 `bias=False` 是因为 BN 的 $\beta$ 可以完成平移学习。

---

## 十五、如何把 BN 和前面的知识连起来

BN 是前面几种思想的合流。第一篇的输入标准化 $x'=\frac{x-\mu}{\sigma}$，把同样的统计思想搬到网络内部。上一篇的 Momentum、Adam 和学习率调度，都在处理如何更稳定地走梯度；BN 则从表示尺度入手，让优化问题变得更容易。普通标准化通常只是数据预处理；BN 是网络的一层，训练时动态使用 batch 统计量，反向传播也必须考虑这些统计量的依赖。

BN 解决了尺度与部分优化稳定性问题，但没有结构上解决深层网络的恒等映射问题。因此下一篇 ResNet 会研究 $y=x+f(x)$，让网络能够轻松学习恒等映射，从而使网络深度大幅增加。

---

## 十六、本篇小结

Batch Normalization 可以概括为：

1. 在每个训练 batch 中，对指定维度的激活计算均值和方差；
2. 将激活标准化为零均值、单位方差附近的数值；
3. 用通道级可学习的 $\gamma,\beta$ 恢复表达能力；
4. 反向传播会考虑均值和方差的梯度传递；
5. 训练时用当前 batch 统计量，并更新运行统计量；
6. 推理时使用运行统计量，BN 退化为固定的仿射变换。

它的价值不只是“让数据看起来更整齐”，而是更稳定的内部尺度更容易优化，从而支持更深网络和更大学习率。但它仍有代价：训练与推理模式需要切换；对小 batch 可能不稳定；统计维度需要匹配网络结构；不能替代残差连接，也不能保证任意深度可训练。

**下一篇**：ResNet——残差连接如何让深层网络更容易训练，以及“网络退化”和“过拟合”的区别。

---

## 参考文献

1. Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *ICML*. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
2. Santurkar, S., Tsipras, D., Ilyas, A., & Madry, A. (2018). How Does Batch Normalization Help Optimization? *NeurIPS*. [arXiv:1805.11604](https://arxiv.org/abs/1805.11604)
3. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
4. Ulyanov, D., Vedaldi, A., & Lempitsky, V. (2016). Instance Normalization: The Missing Ingredient for Fast Stylization. [arXiv:1607.08022](https://arxiv.org/abs/1607.08022)
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
6. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press。
7. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*。[中文在线版](https://zh.d2l.ai/)
