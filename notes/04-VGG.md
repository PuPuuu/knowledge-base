# VGG：重复的小卷积如何构建深层网络

> 《深度学习由浅入深》系列第四篇，核心论文：Karen Simonyan 与 Andrew Zisserman 的 *Very Deep Convolutional Networks for Large-Scale Image Recognition*（ICLR 2015）。
>
> 前置知识：卷积、池化、特征图、感受野、ReLU、Dropout、权重衰减和优化器。AlexNet 用 $11\times11$ 大卷积核和双 GPU 训练把 CNN 推到了大规模自然图像任务上。这篇文章追一个问题：**如果不依赖大卷积核，而是连续堆叠 $3\times3$ 卷积，能否得到更深、也更有效的网络？**

VGG 的思路并不复杂。既然一个 $5\times5$ 卷积可以看见较大的局部区域，那么两层 $3\times3$ 逐步组合，是否也能看见同样大的区域？既然一个小卷积层只包含一次非线性，多个小卷积层能否增加网络的表达层次？

答案是可以，而且这种做法比想象中更有利。VGG 论文比较了不同深度的配置，证明在相同感受野下，几个连续的小卷积核往往比单个大卷积核更好：参数更少、非线性更多、网络更深。

但 VGG 也暴露了 CNN 的瓶颈。它结构整齐，却非常耗计算和显存；它通过堆叠实现深度，但更深处会遇到训练困难。理解 VGG，不只是理解“用很多 $3\times3$”，更是理解卷积网络从“结构设计”走向“深度问题”的转折。

---

## 一、为什么小卷积核可以替代大卷积核

### 1.1 单个 $3\times3$ 卷积看到什么

不考虑通道数，只看空间范围。一个 $3\times3$ 卷积的某个输出位置，会读取上一层对应位置周围的 $3\times3$ 个神经元。

~~~text
输入图像             第一层输出
┌───────┐            ┌───────┐
│       │            │       │
│  ●●●  │───────────▶│   ○   │
│  ●●●  │            │       │
│  ●●●  │            │       │
└───────┘            └───────┘
~~~

一个第一层输出神经元直接受输入中的 $3\times3$ 区域影响。

### 1.2 连续两个 $3\times3$ 形成 $5\times5$ 感受野

现在增加第二个 $3\times3$ 卷积层。第二层的一个输出会读取第一层的一个 $3\times3$ 邻域；这个邻域中的每个第一层单元，又分别读取输入中的一个 $3\times3$ 邻域。

因此，最外层覆盖范围从 $3$ 扩展到：

$$
3+(3-1)=5
$$

一维示意：

~~~text
第一层某个输出位置读取：
          ■ ■ ■

它的相邻位置各自读取：
    ■ ■ ■
        ■ ■ ■
            ■ ■ ■

合起来，第二层看到原始输入的连续 5 个位置。
~~~

所以连续两个步幅为 1 的 $3\times3$ 卷积层，理论上具有 $5\times5$ 的感受野。同理，连续三个 $3\times3$ 卷积层具有：

$$
r=3+(3-1)+(3-1)=7
$$

即 $7\times7$ 的理论感受野。

### 1.3 一般公式

对连续串联的 $L$ 个卷积层，如果卷积核大小为 $k$、步幅为 1，且中间没有池化，那么理论感受野为：

$$
r_L=r_{L-1}+(k-1)
$$

从输入像素的感受野 $r_0=1$ 开始：

$$
r_L=1+L(k-1)
$$

代入 $k=3$：

$$
r_L=1+2L
$$

于是有：

- 1 个 $3\times3$：$3\times3$；
- 2 个 $3\times3$：$5\times5$；
- 3 个 $3\times3$：$7\times7$；
- 4 个 $3\times3$：$9\times9$。

关键词是**连续**。如果两个 $3\times3$ 卷积之间插入池化，由于池化改变采样间隔，感受野公式会不同。

---

## 二、感受野相同，不代表计算完全相同

假设输入与输出通道数都是 $C$，暂时忽略空间位置和偏置。

### 2.1 单个 $5\times5$ 卷积

一个输出通道需要：

$$
5\times5\times C=25C
$$

个空间权重。输出也有 $C$ 个通道时，总权重为：

$$
25C^2
$$

它的计算过程是：

$$
y=\phi(W_5*x+b)
$$

只有一次卷积，接着一次非线性激活。

### 2.2 两层 $3\times3$ 卷积

第一层：

$$
z_1=\phi(W_1*x+b_1)
$$

第二层：

$$
z_2=\phi(W_2*z_1+b_2)
$$

两层权重分别为：

$$
9C^2+9C^2=18C^2
$$

因此，在相同通道数和空间分辨率下：

$$
\frac{18C^2}{25C^2}=\frac{18}{25}=72\%
$$

两个 $3\times3$ 层的权重约为单个 $5\times5$ 层的 72%。三个 $3\times3$ 与单个 $7\times7$：

$$
\frac{3\times9C^2}{49C^2}=\frac{27}{49}\approx55\%
$$

也就是说，三个 $3\times3$ 层的空间权重约为一个 $7\times7$ 层的 55%。

---

## 三、为什么小卷积反而“更强”

### 3.1 非线性次数更多

这是 VGG 最重要的优势。单个 $5\times5$ 卷积再加 ReLU，只有一个非线性层：

$$
x\rightarrow W_5*x\rightarrow \operatorname{ReLU}
$$

两个 $3\times3$ 卷积有两个非线性层：

$$
x\rightarrow W_1*x\rightarrow\operatorname{ReLU}
\rightarrow W_2*\operatorname{ReLU}(\cdot)\rightarrow\operatorname{ReLU}
$$

三层 $3\times3$ 则有三个非线性层。

连续线性层可以合并：

$$
W_2W_1x=(W_2W_1)x=W'x
$$

如果没有非线性，堆叠不会增加表达能力。ReLU 插入卷积之间后，每层可以学习不同的特征组合：

~~~text
第一层：边缘方向
第二层：局部形状
第三层：更复杂的部件
第四层：语义结构
~~~

所以两个 $3\times3$ 不是简单的“两个小窗口相加”，而是：

$$
\text{第一层特征提取}
\rightarrow
\text{非线性变化}
\rightarrow
\text{第二层特征组合}
$$

### 3.2 小卷积核保留更细的空间分辨率

AlexNet 第一层使用 $11\times11$、步幅 4，会很快降低空间分辨率。VGG 使用 $3\times3$、步幅 1、padding 1，卷积层本身保持输出尺寸不变，只在指定阶段使用 $2\times2$、步幅 2 的池化降低分辨率。

这让 VGG 的设计更清晰：卷积负责提取和组合局部特征，池化负责明确缩小空间尺寸。

### 3.3 每个 $3\times3$ 都是最小的空间邻域单元

论文提到，$3\times3$ 是能够同时捕捉左、右、上、下和中心关系的最小卷积核尺寸。更小的 $1\times1$ 卷积只看当前空间位置，不能直接混合邻域空间关系。

所以 $3\times3$ 不是随便选的大小，而是在局部空间建模和计算成本之间的基本单元。

---

## 四、VGG 的整体设计

### 4.1 所有配置共用同一个基本布局

论文中的 VGG 网络使用：

- 输入：$224\times224$ RGB 图像；
- 卷积核：$3\times3$；
- 卷积步幅：1；
- 卷积 padding：1；
- 池化核：$2\times2$；
- 池化步幅：2；
- 隐藏层激活：ReLU；
- 后面接三个全连接层；
- 前两个全连接层：4096 个单元；
- 最后一层：1000 类；
- 输出：softmax。

配置 A-LRN 使用 LRN，但论文报告它没有改善性能，后面的主要配置不再使用 LRN。

### 4.2 卷积层保持空间尺寸

对 $H\times W$ 输入，$3\times3$ 卷积、步幅 1、padding 1 的输出尺寸为：

$$
H'=\left\lfloor\frac{H+2-3}{1}\right\rfloor+1=H
$$

因此 $H'\times W'=H\times W$。VGG 不靠普通卷积缩小图像，而是先让一组卷积提取局部特征，再用池化将空间尺寸减半。

### 4.3 通道数如何变化

VGG 随深度增加通道数：

$$
64\rightarrow128\rightarrow256\rightarrow512
$$

大致是每次经过池化后通道数翻倍。原因是空间位置减少后，每个位置需要表示更广的语义，也需要更多通道存储不同特征：

$$
\boxed{\text{空间变小，通道变多}}
$$

---

## 五、VGG16 逐层解读

VGG16 的 16 指：

$$
13\text{ 个卷积层}+3\text{ 个全连接层}=16
$$

不是 16 个卷积层。

### 5.1 第一阶段

$$
224\times224\times3
\rightarrow
224\times224\times64
\rightarrow
224\times224\times64
\rightarrow
112\times112\times64
$$

### 5.2 第二阶段

$$
112\times112\times64
\rightarrow
112\times112\times128
\rightarrow
112\times112\times128
\rightarrow
56\times56\times128
$$

### 5.3 第三阶段

$$
56\times56\times128
\rightarrow
56\times56\times256
\rightarrow
56\times56\times256
\rightarrow
56\times56\times256
\rightarrow
28\times28\times256
$$

### 5.4 第四阶段

$$
28\times28\times256
\rightarrow
28\times28\times512
\rightarrow
28\times28\times512
\rightarrow
28\times28\times512
\rightarrow
14\times14\times512
$$

### 5.5 第五阶段

$$
14\times14\times512
\rightarrow
14\times14\times512
\rightarrow
14\times14\times512
\rightarrow
14\times14\times512
\rightarrow
7\times7\times512
$$

最后得到 $7\times7\times512$，展平后：

$$
7\times7\times512=25{,}088
$$

### 5.6 分类头

$$
25{,}088\rightarrow4096\rightarrow4096\rightarrow1000
$$

最后 softmax：

$$
p_i=\frac{e^{z_i}}{\sum_{j=1}^{1000}e^{z_j}}
$$

Dropout 用在两个大的全连接隐藏层之间，以减轻过拟合。

---

## 六、VGG 的多个配置

| 配置 | 卷积层数 | 全连接层数 | 总有权重层数 |
|---|---:|---:|---:|
| A | 8 | 3 | 11 |
| A-LRN | 8 | 3 | 11 |
| B | 10 | 3 | 13 |
| C | 13 | 3 | 16 |
| D | 13 | 3 | 16 |
| E | 16 | 3 | 19 |

常见命名中，VGG16 通常对应配置 D，VGG19 对应配置 E。配置 C 加入 $1\times1$ 卷积以增加非线性。

论文的比较说明：增加深度通常降低分类错误；相同深度下，使用 $3\times3$ 空间卷积比用 $1\times1$ 替代部分空间卷积更好。$1\times1$ 可以增加非线性，却看不到邻域；$3\times3$ 同时包含空间交互和通道组合。

---

## 七、VGG 的训练

### 7.1 训练设置

论文的训练大体沿用 AlexNet：

- mini-batch 大小为 256；
- Momentum 为 0.9；
- 权重衰减为 $5\times10^{-4}$；
- 前两个全连接层使用 Dropout，概率 0.5；
- 初始学习率为 0.01；
- 验证准确率不再提升时，学习率乘以 0.1；
- 共训练约 740 万次迭代，约 74 个 epoch。

### 7.2 先训练浅网络，再初始化深网络

训练较深的 VGG 时，论文先训练较浅的配置 A，再用 A 的前四个卷积层和后三个全连接层初始化更深网络的对应层，中间新增层随机初始化。这样做是因为深层网络直接随机初始化可能不稳定；先训练浅网络可以得到较好的起点。论文也说明，后续发现合适的随机初始化（例如 Glorot 初始化）也能训练深层网络。

### 7.3 图像增强

VGG 使用随机裁剪、随机水平翻转、RGB 颜色扰动和多尺度训练。训练时先把图像按比例缩放，再随机裁剪出 $224\times224$ 区域。尺度可以固定为 256 或 384，也可以从 $[256,512]$ 中随机选择。多尺度训练让模型看到不同大小的物体。

---

## 八、测试时为什么要多尺度、多裁剪

同一张测试图像可以缩放到不同大小再送入网络：

~~~text
测试图像
├── 缩放为短边 256
├── 缩放为短边 384
└── 缩放为短边 512
~~~

不同尺度会产生不同的预测，最后把概率平均。物体大小不同，模型在多尺度下观察到的局部结构也不同。

测试时也可以从图像中取出多个裁剪区域，例如四个角、中心及其翻转，对多个裁剪的结果做平均。全卷积测试一次输出多个空间位置的响应；多裁剪则对多个局部窗口分别分类。论文报告两者结合可以进一步提升结果。

论文中的结果包含单模型、多尺度、多裁剪、模型集成等不同设置。例如配置 E 的单模型多尺度验证曾达到约 $24.8\%$ top-1、$7.5\%$ top-5，而多个模型融合、结合密集和多裁剪评估可达到约 $6.8\%$ top-5 error。比较模型时必须同时比较这些条件。

---

## 九、VGG 为什么有效

1. **更深的分层表示**能够学习从边缘、纹理到物体部件的多级组合；
2. **两个 $3\times3$ 与一个 $5\times5$** 具有相同理论感受野，却有两次非线性且空间权重更少；
3. **统一的 $3\times3$ 卷积与池化规则**便于分析和复用；
4. **高分辨率浅层 + 低分辨率深层 + 递增通道**符合视觉特征层次。

---

## 十、VGG 的局限

### 10.1 计算和显存成本高

VGG16、VGG19 的参数仍然达到约一亿多，因为高分辨率卷积层数量多、通道增至 512，三个全连接层也占据大量参数。

### 10.2 全连接头过大

$$
25{,}088\rightarrow4096\rightarrow4096\rightarrow1000
$$

这一步包含上亿个参数，也限制了输入分辨率。后来的网络常用全局平均池化替代全连接层。

### 10.3 深度增加最终遇到瓶颈

VGG16、VGG19 效果不错，但继续简单堆叠会遇到梯度传播路径过长、优化不稳定、误差不一定继续下降等问题。VGG 没有残差连接，这自然引出了 ResNet 的问题：如何让更深的网络仍然可训练。

---

## 十一、VGG 与 AlexNet 的对比

| 维度 | AlexNet | VGG |
|---|---|---|
| 第一层卷积核 | $11\times11$，stride 4 | $3\times3$，stride 1 |
| 卷积核大小 | 混合使用 $11,5,3$ | 主要统一为 $3\times3$ |
| 池化 | 重叠最大池化 | $2\times2$、stride 2 |
| 激活 | ReLU | ReLU |
| LRN | 使用 | 主要配置不使用 |
| 深度 | 8 个权重层 | 11–19 个权重层 |
| 参数 | 约 6000 万 | 约 1.33–1.44 亿 |
| GPU 结构 | 手工双 GPU 分组 | 多 GPU 数据并行 |

两者都是端到端训练的 CNN，都使用 ReLU、Dropout、数据增强和层级特征学习。VGG 的变化是从大卷积核转向小卷积核，从复杂分组转向统一堆叠，并系统比较网络深度。

---

## 十二、用 PyTorch 实现 VGG16

下面是一个便于学习者理解结构的实现。

~~~python
import torch
import torch.nn as nn

def conv_relu(in_channels, out_channels):
    return [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        ),
        nn.ReLU(inplace=True)
    ]

class VGG16(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        layers = []
        layers += conv_relu(3, 64)
        layers += conv_relu(64, 64)
        layers += [nn.MaxPool2d(2, stride=2)]
        layers += conv_relu(64, 128)
        layers += conv_relu(128, 128)
        layers += [nn.MaxPool2d(2, stride=2)]
        layers += conv_relu(128, 256)
        layers += conv_relu(256, 256)
        layers += conv_relu(256, 256)
        layers += [nn.MaxPool2d(2, stride=2)]
        layers += conv_relu(256, 512)
        layers += conv_relu(512, 512)
        layers += conv_relu(512, 512)
        layers += [nn.MaxPool2d(2, stride=2)]
        layers += conv_relu(512, 512)
        layers += conv_relu(512, 512)
        layers += conv_relu(512, 512)
        layers += [nn.MaxPool2d(2, stride=2)]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = VGG16()
x = torch.randn(1, 3, 224, 224)
logits = model(x)
print(logits.shape)  # torch.Size([1, 1000])
~~~

实际工程中也可以直接使用现代框架提供的版本：

~~~python
import torchvision

model = torchvision.models.vgg16_bn(
    weights=torchvision.models.VGG16_BN_Weights.IMAGENET1K_V1
)
~~~

这里的 `vgg16_bn` 加入了 BatchNorm，不等同于原论文原始 VGG16。使用 BatchNorm 时，卷积层通常可以设置 `bias=False`；如果自己手写没有 BatchNorm 的原始结构，则应保留偏置。

---

## 十三、读 VGG 论文时重点看哪里

建议按以下顺序阅读：

1. **Abstract 和 Introduction**：理解“提高深度”这一中心问题；
2. **Section 2.1**：看 $3\times3$、stride 1、padding 1 和 $2\times2$ 池化；
3. **Table 1 和 Table 2**：比较配置 A 到 E 的层数和参数规模；
4. **Section 2.3**：直接看两个 $3\times3$ 与 $5\times5$、三个 $3\times3$ 与 $7\times7$ 的比较；
5. **Section 3**：理解训练、测试和多尺度评估；
6. **Table 3 到 Table 6**：分开看单模型、多尺度、多裁剪和集成结果。

不要只记“VGG16 有几层”，而应回答：为什么选择 $3\times3$？为什么 $3\times3$ 卷积使用 padding 1？为什么池化层用 $2\times2$？为什么高分辨率层通道少，深层通道多？为什么 LRN 被放弃？为什么更深效果变好，但没有无限变好？

---

## 十四、小结

VGG 用最简洁的方式回答：

> 把大卷积核拆成连续的小卷积核，是否能得到同样大的视野，并获得更好的深度表示？

答案是：

$$
\boxed{
3\times3\text{ 的重复堆叠}
\Rightarrow
\text{更大感受野}
+
\text{更多非线性}
+
\text{更少空间权重}
}
$$

具体地：

- 两个 $3\times3$ 卷积等效于一个 $5\times5$ 的理论感受野；
- 三个 $3\times3$ 卷积等效于一个 $7\times7$ 的理论感受野；
- 三层 $3\times3$ 的空间权重约为单个 $7\times7$ 的 55%；
- VGG16 = 13 个卷积层 + 3 个全连接层；
- VGG19 = 16 个卷积层 + 3 个全连接层；
- VGG 的关键是规整、可堆叠、可扩展。

同时也要记住：

- VGG 的参数和计算量很大；
- VGG 没有残差连接；
- 进一步盲目加深会遇到梯度传播和优化问题；
- 因此 VGG 之后的 ResNet 转向解决“如何让几百层网络仍能训练”的问题。

**下一篇**：ResNet——残差连接如何让深层网络更容易训练，以及网络退化与过拟合到底有什么区别。

---

## 参考文献

### 核心论文

1. Simonyan, K., & Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. *ICLR*. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
2. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet Classification with Deep Convolutional Neural Networks. *NeurIPS*. AlexNet。
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*. ResNet。

### 教材与延伸阅读

4. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press，第 9 章卷积网络。
5. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*，卷积神经网络与 VGG 章节。[中文在线版](https://zh.d2l.ai/)
6. Dumoulin, V., & Visin, F. (2016). A Guide to Convolution Arithmetic for Deep Learning. [arXiv:1603.07285](https://arxiv.org/abs/1603.07285)。卷积尺寸、步幅、填充和感受野的系统图解。
