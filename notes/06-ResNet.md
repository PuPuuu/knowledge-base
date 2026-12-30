# ResNet：残差连接怎样让深层网络真正训练起来

> 《深度学习由浅入深》系列第六篇，核心论文：Kaiming He、Xiangyu Zhang、Shaoqing Ren 与 Jian Sun 的 *Deep Residual Learning for Image Recognition*（CVPR 2016，arXiv 2015）。
>
> 前置知识：卷积、池化、ReLU、Batch Normalization、梯度下降和反向传播。前一篇中，BN 通过稳定训练过程中的激活尺度，让深层网络更容易优化。但 BN 之后仍然存在一个问题：**当网络继续加深时，训练误差和验证误差都可能反而上升。** 这不能简单归因于过拟合，而是网络本身变难优化。ResNet 用一个看似很简单的结构——把输入直接加到这一层的输出上——回答了这个问题。

在 VGG 时代，常见的认识是“网络越深，表达能力越强，准确率应该越高”。实际训练却给出了相反的信号：把 VGG 继续堆到更多层，或者把普通卷积网络从 18 层加深到 34 层，训练误差有时反而更大。

这不是因为训练集拟合得不够，而是更深的网络连训练集都学不好。ResNet 的作者把这种现象称为**网络退化**。残差连接就是为了解决这个问题：让每个新增的层块可以学习一个接近 0 的修正量，从而让更深的网络至少不输给较浅的网络。

---

## 一、先分清：过拟合与网络退化不是同一件事

### 1.1 过拟合通常是什么样子

过拟合的典型表现是：

- 训练误差很低；
- 验证误差开始升高；
- 模型把训练集中的噪声也记住了。

用文字画成曲线：

~~~text
误差
 |
 |  \                    验证误差
 |   \                 __/
 |    \____________/
 |  \                      训练误差
 |   \__________________
 +----------------------------- 训练轮次
~~~

过拟合讨论的是“训练集表现”和“新数据表现”之间的差距。问题主要在于泛化。

### 1.2 网络退化的表现

网络退化则是另一种现象：

- 网络层数越来越多；
- 不仅验证误差变差，训练误差也变差；
- 看起来更深网络连最容易拟合的训练集都没有学好。

也就是说，“更深的网络”没有找到比浅网络更好的参数。

~~~text
训练误差
 |
 |                    普通网络：更深反而更差
 |                  __/
 |              ___/
 |          ___/
 |  _______/
 |                      残差网络：更深通常更好
 |             ________/
 |         ___/
 |  ______/
 +----------------------------- 网络层数
~~~

横轴只是示意。关键不是“验证误差高了”，而是**训练误差本身也高**。

### 1.3 为什么理论上的深层网络不应该更差

假设已经有一个训练好的浅网络。要构造一个更深的网络，可以让新增层完成**恒等映射**：

$$
F(x)=x
$$

这样，多加的层什么也不改变：

$$
\text{深层网络的输出}=\text{浅层网络的输出}
$$

从表达能力来看，深层网络至少应该能复制浅层网络的解。因此，最理想的情况下：

- 深层网络的训练误差不高于浅层网络；
- 如果新增层能学到有用的东西，还可能进一步降低误差。

但实际训练中，优化算法往往不能稳定地找到这个恒等解。一个普通的卷积层、ReLU 和权重组合，要恰好学习“输出等于输入”并不容易。

### 1.4 不是简单的梯度消失

VGG 延续 BN 之前，人们常把深层网络难训归因于梯度消失。但 ResNet 论文指出，BN 之后的普通 34 层网络仍然出现退化：

- 网络已经有 BN；
- 训练误差仍然高于 18 层普通网络；
- 反向传播的梯度也没有简单消失到完全学不动。

因此，退化更像是**优化问题**：网络明明有能力表示恒等映射，但优化过程不容易找到它。BN 解决了一部分尺度和稳定性问题，并没有从结构上让“恒等映射”变得容易。

---

## 二、残差连接的核心公式

### 2.1 普通层块在学习完整映射

普通网络中的两层卷积块大致计算：

$$
y=H(x)
$$

其中：

- $x$ 是这个块的输入；
- $H$ 是两层卷积、BN、ReLU 等组成的完整变换；
- $y$ 是输出。

如果希望这个块“什么都不做”，就必须让整个 $H$ 学到恒等映射。卷积权重、偏置和激活函数共同负责这件事。

### 2.2 残差块让层学习“修正量”

ResNet 把输出改为：

$$
y=F(x)+x
$$

其中：

- $x$ 是输入；
- $F(x)$ 是这一块需要学习的残差；
- $x$ 通过一条**恒等捷径**直接加到输出上。

如果把 $F(x)$ 看成“当前层块对输入做的改变”，那么总映射是：

$$
H(x)=F(x)+x
$$

所以残差函数是：

$$
F(x)=H(x)-x
$$

普通块直接学习 $H$，残差块学习 $H-x$，也就是相对于输入的修正量。

### 2.3 为什么这会让恒等映射更容易

如果新增层不需要改变输入，那么残差块只需要让：

$$
F(x)=0
$$

于是：

$$
y=0+x=x
$$

关键不是简单地认为“网络已经有一条线可以直接复制输入，所以一定能学好”，而是：**优化目标从“学会一个完整的恒等变换”变成了“学会接近零的残差”。**

在深层网络中，让多层卷积加 ReLU 的输出精确逼近一个复杂的恒等映射并不容易；但让一个残差分支的权重和输出接近 0，通常更容易优化。于是，增加层数时至少可以接近原来的解，而不是从零开始寻找恒等映射。

论文实验支持了这一点：普通网络加深后训练误差变差，ResNet 加深后训练误差下降。这里并不是说 ResNet 每次都能自动获得全局最优，而是残差参数化为优化提供了更友好的路径。

### 2.4 残差块不是“跳过层”不训练

一个常见误解是：

> ResNet 直接把某些层绕过去，所以相当于少训练了几层。

更准确地说，残差块仍然会计算 $F(x)$，只是最后多加了一个 $x$：

$$
y=\underbrace{F(x)}_{\text{需要学习的分支}}+\underbrace{x}_{\text{恒等路径}}
$$

如果没有残差，块只能从 $F(x)$ 输出；有了残差，块可以把恒等路径作为基准，再学习修正。网络并没有关闭卷积层，只是改变了对它们要学习内容的参数化。

### 2.5 为什么是相加，而不是拼接

相加表示：

$$
y=F(x)+x
$$

输出通道数与输入相同。

如果使用通道拼接，例如：

$$
y=[F(x);x]
$$

输出通道数会变为原来的两倍，后续层需要承担额外的通道维度。

残差连接的目标不是“把两条特征分支都保留下来给下一层看”，而是让一条分支学习修正、另一条路径保留原始表示。因此标准 ResNet 使用逐元素相加。

---

## 三、维度不一致时怎么办

### 3.1 形状相同时直接相加

如果输入和输出形状都是：

$$
x\in\mathbb R^{C\times H\times W}
$$

两层卷积保持通道数和空间尺寸不变，且步幅为 1，那么：

$$
y=F(x)+x
$$

可以直接相加。

例如一个 BasicBlock 中两个 $3\times3$ 卷积都使用：

$$
\text{padding}=1,\qquad \text{stride}=1
$$

输出通道与输入相同，所以空间和通道尺寸不变。

### 3.2 下采样时形状不同

在 ResNet 的每个阶段开始时，通常会：

- 把空间尺寸缩小一半；
- 把通道数增加一倍。

例如：

$$
x\in\mathbb R^{64\times56\times56}
$$

经过步幅 2 的卷积块后：

$$
F(x)\in\mathbb R^{128\times28\times28}
$$

这时不能直接做：

$$
F(x)+x
$$

因为：

$$
128\times28\times28\neq64\times56\times56
$$

### 3.3 用 $1\times1$ 投影调整捷径

解决方式是给捷径也加一个线性投影：

$$
y=F(x)+W_s x
$$

其中 $W_s$ 通常是一个 $1\times1$ 卷积，步幅与 $F$ 分支一致，输出通道数也调整为相同数值。

更具体地：

$$
W_s:\quad x\in\mathbb R^{C_{in}\times H\times W}
\longrightarrow
x_{s}\in\mathbb R^{C_{out}\times H'\times W'}
$$

这样就能相加：

$$
y=F(x)+x_s
$$

这里的 $W_s$ 不是额外的激活函数，也不是让捷径任意改变内容。它是一种匹配形状所必需的线性变换。

论文在 ImageNet 版本中，对尺寸匹配的捷径使用恒等映射，对下采样的捷径使用 $1\times1$、步幅 2 的投影。这样可以尽量减少额外参数和计算。

### 3.4 投影捷径会不会削弱残差思想

会带来一点代价：

- 恒等路径变成了线性投影；
- 投影矩阵需要训练；
- 额外增加一些参数和计算。

但在必须改变空间尺寸和通道数时，这比强行拼接或截断输入更自然。残差思想的核心仍然是：

$$
\text{输出}=\text{主分支结果}+\text{调整后的捷径}
$$

---

## 四、残差连接为什么对优化友好

### 4.1 从梯度路径看

简化地看一个残差块：

$$
y=F(x)+x
$$

损失对输入的梯度可以写成：

$$
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\left(
1+\frac{\partial F}{\partial x}
\right)
$$

或者更展开：

$$
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
+
\frac{\partial L}{\partial y}\frac{\partial F}{\partial x}
$$

这意味着梯度的一部分可以通过恒等路径直接向后传递，另一部分通过残差分支传递。

对比普通层：

$$
y=G(x)
$$

梯度主要是：

$$
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial y}
\frac{\partial G}{\partial x}
$$

如果 $\partial G/\partial x$ 很小，梯度也可能很小。残差结构中，即使 $F$ 的导数很小，仍有 $1$ 这一项让梯度通过。

### 4.2 不能把 ResNet 简化成“解决梯度消失”

“梯度高速公路”是很常见的直觉，但需要谨慎。

- 如果残差分支的权重或导数很大，梯度仍然可能变化；
- $1+F'$ 不是一个永远等于 1 的放大因子；
- 深层网络的梯度稳定性仍然受到初始化、BN、激活和训练设置影响；
- 论文更强调残差块对恒等映射优化的帮助，而不只是梯度数值大小。

更准确的说法是：

> 恒等路径为信息传播和梯度传播提供了直接通道，让优化器不必通过很多非线性层稳定地重建原来的表示。

### 4.3 残差块像一个“基准分类器 + 修正器”

可以把一个深层 ResNet 看成：

~~~text
输入
  ├── 经过多个残差块的表示
  └── 通过恒等路径保留的原表示
          |
          v
        相加
          |
          v
       下一层
~~~

每一层或每一阶段都学习对已有表示的修正。这样网络不需要在每一层都重新生成完整表示，而是逐步调整。

从另一个角度看，ResNet 也可以被视为很多不同深度路径的组合：

$$
y=x+F_1(x)+F_2(x+\cdots)
$$

但这种“路径集成”只是帮助解释的视角，不能理解为每一层都独立训练成一个模型。

---

## 五、ResNet 的整体结构

### 5.1 一个残差块长什么样

最基本的残差块通常包含：

~~~text
输入 x
   |
   +-------> Identity / Projection -----+
   |                                   |
   v                                   |
Conv 3x3 -> BN -> ReLU                   |
   |                                   |
Conv 3x3 -> BN                          |
   |                                   |
   +---------------- + ----------------+
                     |
                   ReLU
                     |
                   输出 y
~~~

用公式表示：

$$
y=\operatorname{ReLU}(F(x)+x_s)
$$

其中：$F(x)$ 是两层卷积、BN 和 ReLU 组成的残差分支；$x_s$ 是恒等输入或投影后的输入；相加后通常再经过 ReLU。原论文的普通残差块使用 ReLU 放在 BN 后、卷积前；残差相加之后再做激活。后续研究提出了 pre-activation 版本，把 BN、ReLU 放到卷积前面，这里先按原版理解。

### 5.2 典型的两层残差块

一个 BasicBlock 大致是：

$$
z_1=\operatorname{ReLU}(BN(W_1*x))
$$

$$
z_2=BN(W_2*z_1)
$$

$$
y=\operatorname{ReLU}(z_2+x)
$$

这里的 $x$ 和 $z_2$ 形状相同，或者在进入相加前通过 $1\times1$ 投影调整形状。这种块主要用于 ResNet-18 和 ResNet-34。

### 5.3 更深的网络使用瓶颈块

当通道数较多时，两个 $3\times3$ 卷积的计算量很大。ResNet-50、101、152 使用 Bottleneck 块：

~~~text
输入 x
  |
1x1 Conv -> BN -> ReLU     降维：例如 256 -> 64
  |
3x3 Conv -> BN -> ReLU     空间特征提取
  |
1x1 Conv -> BN             升维：例如 64 -> 256
  |
  +-------> 相加 <-------- 残差输入
              |
             ReLU
              |
            输出
~~~

公式是：

$$
F(x)=W_3(\operatorname{ReLU}(W_2\operatorname{ReLU}(W_1x)))
$$

这里的三个权重分别对应：

- $1\times1$ 卷积：减少通道数，降低后续 $3\times3$ 卷积的计算；
- $3\times3$ 卷积：处理空间结构；
- $1\times1$ 卷积：把通道数恢复到输出维度。

输入和输出通道数相同时，$1\times1$ 卷积把大通道变小，再变回来；这样可以用较少的计算完成深层堆叠。

### 5.4 为什么叫“瓶颈”

如果直接做一个 $3\times3$ 卷积，通道数很大时计算量会很大。Bottleneck 先把通道压缩到较小的维度，再在低维空间做 $3\times3$ 卷积，最后升回去。它不改变输入输出的主通道规模，却把中间空间计算压缩了。

~~~text
宽通道 -> 窄通道 -> 空间卷积 -> 宽通道
256       64        64          256
~~~

这像一个瓶颈，入口和出口较宽，中间较窄。它用额外的 $1\times1$ 卷积交换计算效率，使 50 层以上的网络在当时的 GPU 上也能训练。

### 5.5 第一阶段为什么要使用 $7\times7$ 卷积

ResNet 的 stem 通常是：

~~~text
Conv 7x7, stride 2, padding 3
BN
ReLU
MaxPool 3x3, stride 2
~~~

原始 ImageNet 输入通常是 $224\times224$。经过 $7\times7$、步幅 2 的卷积和 $3\times3$、步幅 2 的最大池化，空间尺寸从 $224\times224$ 快速降到 $56\times56$，随后才进入通道为 64、128、256、512 的残差阶段。

第一层使用 $7\times7$ 卷积，是为了像 AlexNet 一样快速覆盖较大区域并降低计算成本；后续阶段大量使用 $3\times3$ 小卷积，依靠残差堆叠深度。

### 5.6 ResNet-18 的层数是怎样数出来的

ResNet-18 的结构：

| 阶段 | 模块 | 输出形状 |
|---|---|---:|
| stem | $7\times7$ 卷积 + 最大池化 | $56\times56\times64$ |
| Stage 1 | 2 个 BasicBlock，64 通道 | $56\times56\times64$ |
| Stage 2 | 2 个 BasicBlock，128 通道 | $28\times28\times128$ |
| Stage 3 | 2 个 BasicBlock，256 通道 | $14\times14\times256$ |
| Stage 4 | 2 个 BasicBlock，512 通道 | $7\times7\times512$ |
| 分类头 | 全局平均池化 + 全连接 | 1000 |

这里的 18 个带权重层大约是：

$$
1\text{ 个初始卷积}+8\text{ 个残差块}\times2\text{ 层}+1\text{ 个全连接}=18
$$

ResNet-18 有 8 个 BasicBlock，因为每个阶段有 2 个块：$4\times2=8$。每个块有两层卷积，所以：$1+8\times2+1=18$。

ResNet-34 则把每个阶段替换为更多块，常见块数是 $[3,4,6,3]$，所以有：$1+(3+4+6+3)\times2+1=34$。ResNet-50 使用 Bottleneck，每个阶段块数为 $[3,4,6,3]$，每个 Bottleneck 有 3 层卷积，因此：$1+(3+4+6+3)\times3+1=50$。ResNet-101 和 ResNet-152 的阶段块数分别是 $[3,4,23,3]$ 和 $[3,8,36,3]$。

这里再次提醒：ResNet-18 是 18 个带权重层，不是 18 个卷积层；它包含全连接层，BN 参数也另算，但习惯上的“18 层”通常指带权重的计算层。

### 5.7 全局平均池化替代大分类头

VGG 把 $7\times7\times512$ 展平后接入 $4096\rightarrow4096\rightarrow1000$，这三个全连接层有大量参数。ResNet 通常直接对每个通道做全局平均池化：

$$
z_c=\frac1{HW}\sum_{h,w}X_{c,h,w}
$$

得到一个 512 维向量，再接对 1000 个类别的全连接层。这样分类头的参数远少于 VGG，也不要求分类头必须接收大量空间位置。

---

## 六、论文实验说明了什么

### 6.1 普通更深网络出现退化

论文先比较普通的 18 层和 34 层卷积网络。结果是：

- 34 层网络的训练误差没有比 18 层低；
- 34 层网络的验证误差也更差；
- 这个现象不能用“参数太多导致过拟合”解释，因为训练误差本身已经更差。

这支持了作者的核心判断：深层网络需要解决“可优化性”问题，而不只是需要更多正则化。

### 6.2 加上残差后，更深网络开始受益

使用相同的层数，把普通块替换成残差块以后：

- 34 层 ResNet 优于 18 层 ResNet；
- 更深的网络能够更好降低训练误差和验证误差；
- 残差结构没有显著增加网络表达能力，但改变了优化难度。

这是 ResNet 最重要、也最值得反复看的实验逻辑：**同样的深度、同样的数据、不同的连接方式，会导致不同的优化难度。**

### 6.3 ResNet-152 的规模与结果

论文把残差网络扩展到 152 层。它的层数大约是 VGG 的 8 倍，但计算复杂度反而低于 VGG16 和 VGG19，因为大量使用 $1\times1$ 瓶颈卷积、分类头使用全局平均池化、没有 VGG 那样巨大的 $4096$ 全连接分类头。

论文报告，ResNet-152 单模型在 ImageNet 上的 top-5 错误率约为 $4.49\%$，多个模型集成后竞赛测试的 top-5 错误率达到 $3.57\%$。ResNet 团队在 ILSVRC 2015 分类任务中取得第一名，同时在检测、定位等任务上也有突出表现。COCO 任务中，残差网络也被作为检测和分割的骨干网络使用。

这些数字本身不是本篇的重点。重点是：**残差连接让“152 层网络”从一个难以训练的构想，变成了实际可用、而且在计算成本上具有竞争力的模型。**

### 6.4 捷径方案的对比

论文对恒等捷径、投影捷径和零填充捷径等方案做了比较：恒等捷径把输入直接加到输出上，参数量最少；投影捷径在下采样时用 $1\times1$ 卷积调整维度，效果通常更好，但增加参数；零填充捷径通过补零匹配形状，最简单，但会破坏信息完整性。

对于 ImageNet，论文的残差网络主要采用：形状匹配时直接加输入；形状不匹配时使用 $1\times1$、步幅 2 的投影。这说明残差设计不是简单的“所有连接都直接加 $x$”，而是要根据形状和任务选择如何处理捷径。

---

## 七、ResNet 的训练配方

### 7.1 初始化

原论文使用 He 初始化，配合 ReLU：

$$
\operatorname{Var}(w)=\frac{2}{n_{in}}
$$

对于残差网络深层的 ReLU，He 初始化能帮助信号和梯度在层间传播时保持合理尺度。

### 7.2 BN

每个卷积后通常接 BN：`Conv -> BN -> ReLU`。在残差块内部，BN 用来稳定中间激活。ResNet 没有 VGG 时代那样严重依赖 Dropout，因为 BN 已经提供稳定化，残差结构改善优化，全局平均池化减少了大全连接层，数据增强和深层结构本身也提供正则化。这并不意味着 ResNet 不需要正则化，具体任务中仍然可能使用权重衰减、数据增强、Dropout 或其他正则手段。

### 7.3 优化设置

论文训练 ImageNet 时大致使用：

- SGD + Momentum；
- batch size 256；
- 初始学习率 0.1；
- 验证误差平台出现时将学习率降低 10 倍；
- 权重衰减 $10^{-4}$；
- 数据增强：随机裁剪、水平翻转、颜色扰动；
- 无 dropout。

这些设置与 VGG 的训练思路相近，但 ResNet 的关键差异是残差块结构和更深层次的可优化性。

### 7.4 为什么 BN + ResNet 是组合而不是重复

| 技术 | 主要作用 |
|---|---|
| BN | 稳定每层激活的尺度，改善优化 |
| 残差连接 | 为多层网络保留恒等路径，让网络学习残差 |
| He 初始化 | 配合 ReLU，控制信号初始尺度 |
| 数据增强 | 提升泛化 |
| 全局平均池化 | 减少分类头参数 |

它们不是互相替代关系，而是共同把“很深网络可训练”变成现实。

---

## 八、残差网络和传统网络到底差在哪

### 8.1 普通网络必须逐层重建

普通深层网络：$x_0\rightarrow x_1\rightarrow x_2\rightarrow\cdots\rightarrow x_L$。每个 $x_l$ 都来自前一层的一个高度非线性映射。如果某一层变化过大，信息可能被大幅转换甚至丢失；如果新增层需要学会“保持原样”，它必须自己找到一种近恒等变换。

### 8.2 残差网络每层可以只修正

残差网络：$x_{l+1}=x_l+F_l(x_l)$。每层只需学一个增量 $F_l$。如果还不需要改变前一层表示，可以让 $F_l$ 接近 0；如果需要改变，才学习非零修正。这使深层网络的优化路线更像：

~~~text
保留已有表示 -> 学习少量修正 -> 学习少量修正 -> ...
~~~

而不是：

~~~text
每层都重新生成完整表示
~~~

### 8.3 “恒等路径”并不等于“残差路径消失”

即使 $F_l$ 学成了非零，恒等路径依然存在；反过来，即使训练最后没有使用某种简单路径，网络也可以利用复杂分支。残差结构只是给优化器一个更方便的起点和更强的可训练性。

---

## 九、ResNet 的局限和容易误解的地方

### 9.1 更深不等于无上限提升

ResNet 解决了深层网络退化的很大一部分问题，但继续增加到非常深的网络仍然会遇到计算和显存成本、优化继续变难、参数和训练数据之间的平衡、训练配方、初始化和正则化依赖等问题。不能把 ResNet 理解成“多少层都能随便训练”。

### 9.2 残差连接不是 ResNet 的全部

ResNet 的成功还依赖卷积、BN、瓶颈结构、全局平均池化、数据增强、SGD + Momentum 和正确初始化。结构、训练和工程实现共同决定结果。

### 9.3 不是所有 $x$ 都能直接相加

在需要改变空间尺寸或通道数时，必须使用投影或零填充等方法匹配形状。直接写 $y=F(x)+x$ 只在 $F(x)$ 和 $x$ 的形状一致时成立。

### 9.4 ResNet 没有消除过拟合

ResNet 提升了可训练性，但深层模型仍然可能过拟合。训练时仍需要数据增强、权重衰减、早停、根据任务选择合适规模，以及在数据不足时使用预训练模型或冻结部分层。

### 9.5 预激活版不是原版

原始 ResNet 论文主要讨论的是 `Conv -> BN -> ReLU -> Conv -> BN -> 加 x -> ReLU`。后续的 ResNet-v2 把 BN 和 ReLU 放到卷积前面，形成 pre-activation 结构，进一步改善非常深网络的优化。两者都属于残差思想，但具体实现不是同一个版本。

---

## 十、从 ResNet 向现代网络延伸

### 10.1 ResNet 成为视觉骨干

ResNet-50、ResNet-101 长期是目标检测、实例分割、图像分类等任务的重要骨干网络。一个网络先在 ImageNet 上预训练，再迁移到其他任务，是常见做法。

### 10.2 残差思想进入更多领域

残差连接的抽象形式 $y=F(x)+x$ 不只适用于 CNN：Transformer 的每个子层都有残差连接；U-Net 等分割网络的跳跃连接也有类似思想，但 U-Net 的连接常是特征拼接；递归网络、生成模型和强化学习网络中也大量使用残差路径。需要区分：

| 结构 | 连接方式 | 目的 |
|---|---|---|
| ResNet 残差连接 | 相加 $F(x)+x$ | 学习残差，改善深层优化 |
| U-Net 跳跃连接 | 通道拼接 | 把浅层的高分辨率特征传给解码器 |
| DenseNet 连接 | 多前层特征拼接 | 复用特征、增加信息流 |
| Transformer 残差 | 子层输出加输入 | 稳定深层堆叠 |

它们都利用“直接连接”，但数学形式和目的不同。

### 10.3 为什么 ResNet 与 BN 经常一起出现

BN 让每层激活保持在合理尺度；残差让深层网络有恒等路径。两者共同作用时，深层 CNN 的训练比没有 BN、没有残差的普通 CNN 稳定得多。现代许多网络正是以 `Conv + BN + ReLU + Residual` 作为基础模块。

---

## 十一、用 PyTorch 实现一个 BasicBlock

下面代码只保留结构核心，便于理解残差连接。

~~~python
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)
~~~

这里“如果形状一样直接加，如果不一样用投影”的对应关系是：

~~~python
if stride != 1 or in_channels != out_channels:
    self.shortcut = 1x1 卷积 + BN
else:
    self.shortcut = nn.Identity()
~~~

### 11.1 一个完整的小型 ResNet-18 骨架

~~~python
class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        self.stage1 = self.make_stage(64, 64, 2, stride=1)
        self.stage2 = self.make_stage(64, 128, 2, stride=2)
        self.stage3 = self.make_stage(128, 256, 2, stride=2)
        self.stage4 = self.make_stage(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    @staticmethod
    def make_stage(in_c, out_c, blocks, stride):
        layers = [BasicBlock(in_c, out_c, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
~~~

训练时可以使用：

~~~python
model = ResNet18(num_classes=1000)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1, momentum=0.9, weight_decay=1e-4
)
x = torch.randn(2, 3, 224, 224)
logits = model(x)
print(logits.shape)  # [2, 1000]
~~~

这里没有手动加 softmax，因为 nn.CrossEntropyLoss 接收的是 logits。

---

## 十二、怎样阅读 ResNet 原论文

建议按以下问题阅读：

1. **Abstract**：网络退化是什么问题，ResNet 如何回答？
2. **Introduction**：为什么增加层数理论上应有用，但实际没有？
3. **Section 2 的残差学习框架**：重点看 $F(x)+x$ 和投影捷径；
4. **Section 3 的 ImageNet 实验**：比较 plain 18/34 与 ResNet 18/34；
5. **Bottleneck section**：理解 $1\times1$、$3\times3$、$1\times1$ 的设计；
6. **CIFAR 实验**：看不同捷径方案和不同深度；
7. **结果表**：注意单模型、多尺度、集成结果的区别。

阅读时要区分三种问题：表达能力（网络能不能表示目标函数）、优化能力（梯度下降能不能找到好的参数）、泛化能力（找到的参数能不能用于新数据）。ResNet 主要首先解决的是第二种问题。它没有改变网络输入输出的基本形式，也没有凭空增加无限表达能力，而是让深层网络更容易优化。

---

## 十三、本篇小结

可以把 ResNet 的核心逻辑压缩如下：

1. VGG 说明更深网络可以学习更复杂的层级特征；
2. 但普通深层网络会出现训练误差变差的退化现象；
3. 理论上更深网络可以复制浅层解，只需让新增层学习恒等映射；
4. 普通非线性层不容易优化出恒等映射；
5. 残差块改为 $y=F(x)+x$；
6. 新增层只需要学习 $F(x)=0$，即可接近恒等映射；
7. 形状不一致时，用 $1\times1$ 投影调整捷径；
8. 残差连接为信息和梯度提供恒等路径，也让每层学习修正而不是重建；
9. 更深网络因此更容易训练，ResNet-152 可以实际运行并取得当时领先结果；
10. ResNet 依然依赖 BN、He 初始化、数据增强、SGD 和合适正则化；
11. ResNet 的成功推动了残差结构在视觉、序列和 Transformer 网络中的广泛使用。

用一句话概括：**ResNet 不是让网络强行学会“每层都做复杂变换”，而是让每一层先有一个“保持原样”的基准，再在这个基准上学习需要改变的部分。**

---

## 参考文献

### 核心论文

1. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity Mappings in Deep Residual Networks. *ECCV*. [arXiv:1603.05027](https://arxiv.org/abs/1603.05027)。ResNet-v2 和 pre-activation 结构。
3. Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *ICML*. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
4. Simonyan, K., & Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. *ICLR*. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)

### 后续与延伸

5. Xie, S., Girshick, R., Dollár, P., Tu, Z., & He, K. (2017). Aggregated Residual Transformations for Deep Neural Networks. *CVPR*. ResNeXt。
6. Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *CVPR*. DenseNet。
7. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press。
8. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*。[中文在线版](https://zh.d2l.ai/)。
