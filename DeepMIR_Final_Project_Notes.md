# DeepMIR Final Project 讨论整理：跨年代 / 跨语言的 Sampling 与 Interpolation 生成

> 整理日期：2026-11-16
> 灵感来源：The Weeknd〈Hong Kong〉（2026）sample 了王菲 1993 年的粤语歌〈季候風〉
> 相关资料：[投影片](https://claude.ai/artifact/9FqotEFfxFwEsTT93ZrRsk) · [讨论文件](https://claude.ai/artifact/UrAYTUb5YsjJKUkAaHEDbP) · 文献整理 PDF（Cross-Lingual_Melody_Quotation_Survey.pdf）

---

## 0. 一句话版本

给定歌手 A 的风格，系统自动从歌曲池中找出风格相符的现有歌曲 B（可能来自不同年代或不同语言），截取 B 的一个片段，并围绕这个片段生成一首属于 A 的新歌，让 B 片段自然地融进去。

**目前建议的路线：**
1. **v1**：同语言（英文）、跨年代（90s R&B → 现代 R&B）、**sampling**（B 原始录音），直接用音讯 outpainting。这是 baseline。
2. **v2**：同样设定，改成 **先规划乐谱，再生成音讯**，比较衔接是否更自然。
3. **v3（延伸）**：跨语言（粤语、日语、韩语的 B），也就是〈Hong Kong〉的情况。
4. 其他延伸：interpolation（B 旋律重唱）、interplay transfer（转移人声与伴奏的搭配关系）。

---

## 1. 核心概念：任务层与技术层

### 1.1 任务层：从 B 拿什么、成品是谁的

| 任务 | 从 B 拿什么 | 成品是什么 | 例子 |
|---|---|---|---|
| **Cover** | B 整首的旋律、和弦、结构 | B 的新版本 | 讲义里的 cover song generation |
| **Sampling** | B 的一段**原始录音** | 新歌，里面放了 B 的录音 | 〈Hong Kong〉 |
| **Interpolation** | B 的一段**旋律**，重新演唱 | 新歌，引用了 B 的旋律 | 原本的 idea |

### 1.2 技术层：哪些已知、哪些要补

| 技术 | 已知 | 生成 | 对应 |
|---|---|---|---|
| **Inpainting** | 前后段 | 中间 | MuLaCover ρ=1 |
| **Outpainting** | 中间段 | 前后延伸 | MuLaCover ρ=0，**我们主要用这个**：固定 B 片段，生成前后的 A |

Inpainting 和 outpainting 不是任务，是生成技术；上面任何一种任务都可以选用。

### 1.3 和 DJ mixing 的差别
- DJ 是把两首**现成**的歌接在一起，没有生成新内容。
- 我们是围绕 B 片段**写出新的 A 段落**，并调整 A（必要时也调整 B），让它们听起来是同一首歌。

---

## 2. 讲义分析（Lecture 10: Cover Song Generation, 譚至斌 Chih-Pin Tan）

### 2.1 讲者的 cover vs 我们的题目
- 讲者把 cover 定义为"保留内容的风格转换"（p.19、p.30）：保留整首歌，B 由使用者指定。
- 我们只保留一段，前后都是新写的，B 还要自动检索；跨语言版本还要换语言。
- 多出的难题：段落衔接、粤语声调、选哪首 B。
- 在 p.8 的版本分类（Yesiler et al. 2021）中，interpolation 版本落在 **Translation × Quotation**。表格数值是从投影片图片读出的，需对照原文确认。

### 2.2 讲义中可借用的想法
| 页数 | 想法 | 怎么用 |
|---|---|---|
| p.40 | **MuLaCover 局部条件生成**（αT、βT、ρ） | 最适合：ρ=0 即 outpainting；lead sheet 正规化到 120 BPM；stage 3 cross-cover LoRA 可改成跨年代、跨语言配对 |
| p.7–9 | Version identification（VI） | 评估 B 片段是否还认得出来 |
| p.31–32 | 哪些音符必须保留 | 定义"引用强度" |
| p.35–36 | PiCoGen2：拍对齐数据，冻结 SheetSage，训练 adaptor | 乐谱条件的 adaptor 设计 |
| p.46 | 讲者欢迎联系 | 可请教 |

---

## 3. 研究方向比较

| | Sampling | 旋律 Interpolation | Interplay transfer |
|---|---|---|---|
| 从 B 拿什么 | 原始录音片段 | 一段旋律（音符） | 人声与伴奏的搭配方式（例如人声停、伴奏接） |
| B 在成品里 | 原音原味 | 听得出旋律，重新演唱 | 听不出旋律，只留"互动手法" |
| 歌词问题 | 无 | 有（重唱需要歌词） | 有 |
| 难度 | 最低 | 中 | 高 |
| 研究深度 | 要靠"不相容分析"撑起来 | 中 | 高，有理论分析空间 |
| 版权 | 最敏感（录音和词曲都是 B 的） | 词曲授权 | 较低 |
| 定位 | **v1 主轴** | 延伸 / 对照组 | 进阶延伸 |

### 3.1 Interplay transfer 补充（之前讨论的方向）
- 四个层次：时间、角色、内容关系、能量。
- 表示法：beat-grid 上的人声活动 v(t) 和伴奏活动 a(t)。
- 指标：response rate、latency、length、complementarity。
- 不相容类型：时间、密度、速度、和声、音色。

---

## 4. 为什么选"跨年代、同曲风"当主轴

| | 跨语言 | 跨年代、同曲风（如 90s R&B → 现代 R&B） |
|---|---|---|
| 歌词 | 换语言，粤语还有声调问题（难） | 同语言，没有声调问题 |
| 数据 | 粤语、日语、韩语 R&B 少，标注差 | 英文 R&B 多，metadata 有发行年份 |
| A、B 的落差 | 多为语言与音色 | 系统性、可量化：速度、律动、和声、制作 |
| 先例 | 〈Hong Kong〉 | 现代 R&B 大量引用 90s/00s R&B |

〈Hong Kong〉本身同时跨年代和跨语言，所以"同/不同语言 × 同/不同年代"的 2×2 设计是自然的延伸。

### 4.1 跨年代的不相容（核心研究问题）

> 一段旧年代的录音放进新年代的歌里，A 和 B 各要调整什么，才听起来像一首歌，而不是硬接？

| 层面 | 90s R&B（B） | 现代 R&B（A） | 调整方式 | 属于哪一层 |
|---|---|---|---|---|
| 速度与律动 | 约 90–100 BPM，swing 16 分音符 | 半速感，hi-hat 是直拍 | A 配 B 的速度，或对 B time-stretch | 乐谱层 |
| 调性 | B 原调 | A 想用的调 | A 配 B 的调，或对 B pitch-shift | 乐谱层 |
| 和声 | 七、九和弦，较密 | 两和弦循环，较疏 | A 的和弦顺着 B 走 | 乐谱层 |
| 音色与制作 | 较干、动态大、偏 lo-fi | 808、大量混响、很满 | 对 B 滤波或 EQ，或 A 往复古靠 | 音讯层 |

**实验**：每关掉一种调整（ablation），衔接自然度掉多少？由此回答"哪种不相容最致命"，以及"跨年代的落差主要是作曲上的还是制作上的"。

---

## 5. 系统架构

### 5.1 v1：直接音讯 outpainting（baseline）
1. **检索 B**：MERT 或 MuQ embedding 找风格接近的歌，再用年代分类器选出旧年代的歌（也可用 CLAP 文字查询，如 "90s R&B"）。
2. **选片段**：All-In-One 或 madmom 找段落与拍点，挑可 loop 的 2、4 或 8 小节（hook 或前奏）。
3. **处理 B**：Demucs 分离音轨（可只取人声或伴奏），做变速、变调、滤波。
4. **生成 A**：B 片段固定，ACE-Step repaint 在前后生成；或用 YuE 把 B 当 audio prompt。
5. **评估**（见第 9 节）。

### 5.2 v2：先规划乐谱，再生成音讯
**第一阶段（符号层）**
1. 分析 B 片段：调性、速度、拍点、和弦、段落位置（SheetSage、All-In-One、和弦辨识）。
2. 规划 A 的乐谱：速度和调性对齐 B；和弦在接缝处顺着 B 走；决定 B 放在哪（前奏、副歌前、桥段）；写 A 段主旋律。
3. 输出 lead sheet 或 MIDI，标出"B 片段固定不动"。

**第二阶段（声学层）**
- A 段：照乐谱渲染成音讯。
- B 段：直接贴原录音（sampling），或照乐谱重唱（interpolation）。
- 接缝：用 inpainting 补几拍过渡，处理音色和混音落差。

**好处**：可控、可解释、容易做 ablation，直接对应"哪些部分需要调整"。
**缺点**：转录误差会累积；音讯模型不一定听乐谱的话（可用"乐谱依从度"当指标）；工程量较大。

v1 对比 v2 本身就是一个干净的实验：**显式乐谱规划能不能改善跨年代 sampling 的衔接？**

### 5.3 v3：跨语言
流程几乎不变，只把检索池换成粤语、日语、韩语歌。新问题：
- 跨语言检索：英文 R&B 和粤语 R&B 的风格 embedding 对不对得上。
- 听感：A 英文、B 粤语，code-switching 会不会突兀（听测比较）。
- 可拿〈Hong Kong〉当案例：系统会不会也挑到类似〈季候風〉的歌？

---

## 6. 模型清单

| 阶段 | 模型 | 备注 |
|---|---|---|
| 风格、年代分析与检索 | MERT、MuQ embedding + 小分类器；CLAP；CLaMP 3；Music Era Recognition（He et al. 2024） | 年代分类器同时当评估指标 |
| 音源分离 | Demucs（htdemucs） | |
| 旋律、lead sheet | SheetSage；YourMT3 备用 | |
| 拍点、结构 | All-In-One、madmom | |
| 符号层规划 | 规则式（baseline）；Anticipatory Music Transformer（符号 infilling）；LLM | |
| 乐谱转音讯 | JASCO（和弦、鼓、旋律条件）；MuseControlLite（旋律、节奏、动态，支持 in/outpainting）；SoulX-Singer（MIDI + 歌词 → 人声）；MuLaCover、YuE2（需确认是否开源） | |
| 音讯生成 | **ACE-Step 1.5**（开源，repaint，12 GB 可跑 LoRA，最稳）；YuE（in-context）；DiffRhythm；HeartMuLa；SongEcho、MPEcho | |
| 跨语言歌声 | SoulX-Singer（普通话、英文、粤语）；TCSinger 2；BiSinger | |
| 粤语填词 | ToneCraft；ARIA | 延伸用 |
| 评估 | VI 模型（CoverHunter、CLEWS）；样本识别模型；FAD；CLAP score；Whisper（WER） | |

开工前要逐一确认代码、权重和输入格式是否公开。

---

## 7. 数据集

### 7.1 歌曲池与风格、年代标签
| 数据集 | 内容 | 用途 |
|---|---|---|
| Music4All | 约 10.9 万首，30 秒片段，含曲风与发行年份 | B 歌曲池 |
| FMA | 含 Soul-RnB 曲风与发行日期，CC 授权 | 公开 demo 安全 |
| MTG-Jamendo | CC 授权，含曲风标签 | 公开 demo 安全 |
| Discogs-VI-YT | 约 49.3 万个版本、9.8 万个 clique，含年份与国家 | 见下 |

### 7.2 微调用配对（关键）
- **Discogs-VI-YT 按年份差过滤**：同一 clique 中，一个版本来自 90 年代，另一个晚 15 年以上 → 真实的"同曲不同年代"配对。
- **Discogs-VI-YT 按国家过滤**：得到跨语言配对。特别是 **80–90 年代大量粤语流行曲翻唱日本歌**，筛"日本版 + 香港版"的 clique，就有真实的跨语言旋律配对。
- **合成配对**：
  - 抽 90s 歌的旋律，用 ACE-Step 以现代风格重新生成。
  - 接缝训练：拿一首现代歌，把中间几小节换成另一首旧歌片段，让模型学着补回过渡。

### 7.3 旋律、歌词、歌声
| 数据集 | 内容 |
|---|---|
| DALI | 约 5000 首，人声音符与歌词对齐 |
| GTSinger | 9 种语言、20 位歌手、80 小时 |
| SingStyle111 | 111 首、8 位歌手、多语言多风格，CC BY 4.0 |
| Opencpop / M4Singer | 华语歌声 + 乐谱 |
| POP909 | 华语流行钢琴 MIDI |
| ARIA 数据集 | 粤语演唱与粤拼、0243 对齐（需确认是否公开） |

### 7.4 其他
- WhoSampled：有大量真实的"新歌引用旧歌"配对，但没有公开数据集，也不适合大量抓取，只适合人工挑几十组当测试案例。

---

## 8. 前处理

1. 统一采样率、声道，切成固定长度。
2. Demucs 分离人声与伴奏。
3. 拍点、小节、段落标注（All-In-One、madmom）。
4. 调性、和弦辨识。
5. 旋律转录（SheetSage、YourMT3），正规化到固定 BPM（参考 MuLaCover 的 120 BPM）。
6. 歌词转录（Whisper），与音符对齐。
7. 年代、曲风标签整理（metadata + 年代分类器补齐）。
8. 文字描述（CLAP 或 LLM 自动生成，再人工检查），供 LoRA 训练用。
9. 建立配对（Discogs-VI 过滤 + 合成）。
10. 切分训练、验证、测试集，确保同一首歌或同一 clique 不跨集合。

---

## 9. 评估

### 9.1 衡量 A 拿了 B 多少（"刻意拿的"应高、"不小心拿的"应低）
1. **拿了多长**：B 片段占全曲的时间或小节比例。
2. **拿得多像**（B 片段内）：
   - 旋律：转成音程序列（移调不变），用 DTW 或编辑距离对齐。
   - 节奏：起音位置在拍格上的重合率。
   - 和弦：逐拍一致率。
   - 听不听得出来：VI 或样本识别模型能否检索回 B。
3. **引用强度旋钮 k**：保留 B 音符的比例。画"k 对 VI 识别率"曲线，回答"保留多少才认得出"。
4. **不小心拿了多少**（最重要）：对 A 段做相同检查，确认不像 B；与训练集比对（memorization check）；歌词 n-gram 重叠检查。

### 9.2 生成品质
- **接缝**：接缝前后的特征跳变；接缝处 token perplexity（借自 LoopGen）。
- **年代感**：年代分类器判断 A 段是否像新年代。
- **音质**：FAD。
- **文字一致**：CLAP score。
- **歌词清晰度**：Whisper 转写后的 WER。
- **乐谱依从度**（v2）：生成音讯转回乐谱，与规划比对。
- **主观听测**：自然度、是否听得出 B、整体喜好。

### 9.3 Baseline 与对照
- 直接剪接（无生成）：最接近 DJ。
- v1 音讯 outpainting vs v2 乐谱规划。
- sampling（原录音）vs interpolation（重唱）。
- 有 LoRA vs 无 LoRA。
- 各项调整的 ablation（速度、调性、和声、音色）。

---

## 10. 歌词

拆成"写词"和"唱出来"两步：

**写词**
- A 段：LLM 按风格写英文词即可；生成模型会自己配旋律，没有对齐问题。
- B 段：
  | 做法 | 难度 | 说明 |
  |---|---|---|
  | 保留 B 原歌词 | 最简单 | 原歌词也有版权，只适合课堂展示 |
  | 新词填进 B 旋律 | 中 | 数音符、标强拍，LLM 按音节数与重音写词；CMUdict 检查；可参考 REFFLY |
  | 新词换语言 | 最难 | 再加声调约束（ToneCraft、ARIA） |
- **Sampling 版本完全没有 B 段歌词问题。**
- 跨语言时可学〈Hong Kong〉：B 段保留原语言原词，A 段英文新写 → code-switching，免去翻译与声调配词。

**唱出来**
- ACE-Step、YuE：歌词 + 风格 → 整首歌。
- SoulX-Singer：歌词 + MIDI → 精准人声，再混音。
- 常见问题：咬字含糊、漏字。多生成几版，用 Whisper 算 WER 自动筛选。

**原则**：歌词不当研究重点，只要不出错、听得清楚。

---

## 11. LoRA（微调方法）

### 11.1 是什么
冻结原模型权重 W，只训练一个低秩修正量：

$$W' = W + BA,\quad A \in \mathbb{R}^{r\times d},\ B \in \mathbb{R}^{d\times r},\ r \ll d$$

r = 16、d = 4096 时，可训练参数不到原本的 1%。可以想成 ΔW 的低秩近似（类似 SVD 截断）。

| | 完整微调 | LoRA |
|---|---|---|
| 训练参数 | 全部 | <1% |
| GPU | 多张高阶卡 | 一张 12–24 GB |
| 数据量 | 大量 | 几十到几百首 |
| 存档 | 数 GB | 几十 MB |
| 切换 | 麻烦 | 随插随拔 |

### 11.2 在本项目的用途
1. **年代或风格 LoRA**：用现代 alt-R&B 训练，让 A 段更像新年代（实验：有无 LoRA 用年代分类器比较）。
2. **接缝 LoRA**：用合成的"旧片段接新段落"数据，教模型做过渡。比较有研究味。
3. **风格 LoRA**：避免模仿特定真实歌手的声线，用"风格"而非"特定歌手"。
4. **乐谱条件 adaptor**：让音讯模型更听乐谱的话（类似 PiCoGen2、MuLaCover stage 3）。

### 11.3 流程（以 ACE-Step 为例）
准备音频与文字描述 → 前处理 → 设 rank（先试 16）、学习率、步数 → 训练几小时到一天 → 推理时调 LoRA scale（0.5–1.0）→ 比较有无 LoRA。

### 11.4 注意
- 过拟合 → 模型背训练集 → 抄袭风险（用 9.1 第 4 点检查）。
- scale 太高会盖掉 B 的原味（也可当实验变量）。
- 文字描述品质影响很大。

---

## 12. 版权与抄袭

- 关键在**有没有授权**和**有没有标明来源**，不在技术本身。
- 业界 sampling 和 interpolation 都是常规做法，前提是取得授权（clearance）并署名。
  - Sampling：录音 + 词曲两边授权。
  - Interpolation：主要是词曲授权。
- 本系统 B 是检索出来、明确知道来源的，本身带有来源记录，比一般 AI 生成更透明。
- **真正的风险**：模型在 A 段**无意间**复制了别人的旋律。9.1 第 4 点的检查就是系统内建的"防抄袭检测"。

**课程项目建议**
1. 报告与 demo 中明确标注每个 B 的歌名与作者。
2. 公开 demo 用公有领域或 CC 授权的歌（FMA、MTG-Jamendo）；受版权保护的流行歌只在课堂内展示。
3. 报告加一段伦理讨论：引用强度、来源标注、memorization 检查。

（非法律意见；各国没有固定的"多像算侵权"比例，看是否构成实质相似。）

---

## 13. 现有相关工作

### 13.1 年代识别
- **Music Era Recognition**（He et al., 2024, arXiv 2407.05368）：以监督式对比学习从音频预测年代，作者称是首个自动年代辨识方法。
- Mauch et al. 2015：1960–2010 美国流行音乐演变（背景引用）。

### 13.2 样本识别（检索端 / 评估端）
- **Riou, Serrà, Mitsufuji 2025**（Sony AI, arXiv 2510.11507）：多音轨对比学习做样本识别；指出缺乏大规模标注数据。
- **Cheston, Van Balen, Durand 2025**（arXiv 2502.06364）：用音源分离建人造数据集，可辨识商业 hip-hop 的真实 sample。
- **Van Balen, Serrà, Haro**：首次把自动样本识别提为 MIR 研究方向。

### 13.3 风格转换与生成
- MuseMorphose（Wu & Yang）：符号音乐风格转换。
- ImprovNet：可控制风格转换程度与结构相似度（≈ 引用强度）。
- Meade et al. 2019：time-period conditioning（古典、符号层）。
- 李宗阳（Li Su）团队：按年代的音乐与画作跨模态风格转换（台湾团队，可请教）。
- **Diff-A-Riff**（Sony CSL 2024）：根据既有音讯上下文生成新伴奏层，可用文字或参考音频引导 → 接近"围绕 B 生成 A"。
- **LoopGen**（2025）：可循环生成，用接缝处 token perplexity 评估 → 借来评估 A↔B 接缝。
- **MusiComb**（Bologna）：基于 sample 的音乐生成原型（规则式）。
- LoopNet：以直觉参数生成 loop。

### 13.4 Cover 生成（讲义）
- MuLaCover、YuE、YuE2、SongEcho、MPEcho、PiCoGen2、ACE-Step、DiffRhythm、HeartMuLa、MusicGen-Style。

### 13.5 跨语言歌词与歌声
- **Songs Across Borders**（Ou et al., NUS, ACL 2023）：可唱歌词翻译，形式化为有约束翻译。
- **LTAG**（Alibaba, EMNLP Findings 2023）：歌词翻译与旋律对齐联合建模。
- **REFFLY**：对齐旋律的歌词修订框架。
- **ToneCraft**（EMNLP 2025）：粤语声调与旋律和谐的歌词生成。
- **ARIA**（2026）：从演唱录音生成粤语歌词，含粤拼 / 0243 对齐数据集。
- LREC 2024：基于 scansion 的声调配旋律歌词生成，不需平行数据。
- SoulX-Singer、TCSinger 2、BiSinger、Transinger：跨语言歌声合成。

### 13.6 Gap
- 识别端会认年代、会找 sample，但不生成。
- 生成端会做风格转换，但多为 MIDI、整首转换，不是"保留旧片段，写新歌"。
- **没找到"自动找旧歌片段 → 跨年代生成新歌 → 用识别模型评估"的完整系统。** 这是我们的切入点。

---

## 14. 分工（3 人）

| 成员 | 负责 |
|---|---|
| 成员 1：分析与检索 | 数据集整理、前处理、风格与年代 embedding、年代分类器、B 检索、片段选择 |
| 成员 2：乐谱规划 | B 片段的乐谱分析、A 的乐谱规划（规则式 → 模型）、ablation 设计 |
| 成员 3：音讯生成与评估 | ACE-Step outpainting / repaint、LoRA 微调、接缝处理、所有评估指标与听测 |

---

## 15. 风险

| 风险 | 对策 |
|---|---|
| 研究深度不足，像 DJ | 把重点放在"不相容分析"与 ablation |
| 自动转录误差 | 挑转录干净的 B，或人工校正部分歌曲 |
| 模型不听乐谱 | 加"乐谱依从度"指标；必要时用 LoRA 或 adaptor |
| 模型无意抄袭 | memorization 检查 |
| 版权 | 公开 demo 用 CC 歌曲；标注来源 |
| 某些模型未开源 | 以 ACE-Step 1.5 为保底 backbone |
| GPU 不足 | 用 LoRA；缩短片段长度 |

---

## 16. 待团队决定

1. 主轴确认：v1 sampling（跨年代、同语言）是否作为起点？
2. 风格范围：只做 R&B，还是加入其他曲风？年代切分（例如 90s vs 2015 后）？
3. B 歌曲池来源：Music4All、FMA、Discogs-VI 哪个为主？
4. Backbone：ACE-Step 1.5 或 MuLaCover（看开源状况与 GPU）。
5. 是否做 v2（先乐谱后音讯）？是否做 v3（跨语言）？
6. LoRA 训练什么：年代风格 LoRA 或接缝 LoRA？
7. 分工与时程。
8. 是否联系讲者 譚至斌 请教。

---

## 17. 参考来源

- [Music Era Recognition (arXiv 2407.05368)](https://arxiv.org/abs/2407.05368)
- [Automatic Music Sample Identification with Multi-Track Contrastive Learning (arXiv 2510.11507)](https://arxiv.org/html/2510.11507v2)
- [Automatic Identification of Samples in Hip-Hop Music (arXiv 2502.06364)](https://arxiv.org/abs/2502.06364)
- [Sample Identification in Hip Hop Music (Van Balen et al.)](https://www.iiia.csic.es/media/filer_public/4f/fe/4ffe4c5b-f001-4a19-bcbb-d91030aa237a/5014.pdf)
- [MuseMorphose (arXiv 2105.04090)](https://arxiv.org/pdf/2105.04090v2.pdf)
- [ImprovNet (arXiv 2502.04522)](https://huggingface.co/papers/2502.04522.md)
- [Exploring Conditioning for Generative Music Systems (arXiv 1907.04352)](https://arxiv.org/pdf/1907.04352v2)
- [Crossing You in Style (arXiv 2009.08083)](https://arxiv.org/abs/2009.08083)
- [Diff-A-Riff (arXiv 2406.08384)](https://export.arxiv.org/pdf/2406.08384)
- [LoopGen (arXiv 2504.04466)](https://arxiv.org/html/2504.04466v1)
- [LoopNet (arXiv 2105.10371)](https://arxiv.org/abs/2105.10371)
- [MusiComb: Towards Intelligent Music Production](https://ceur-ws.org/Vol-3519/paper5.pdf)
- [Songs Across Borders (ACL 2023)](https://aclanthology.org/2023.acl-long.27.pdf)
- [LTAG (EMNLP Findings 2023)](https://preview.aclanthology.org/fix_video/2023.findings-emnlp.3.pdf)
- [REFFLY (arXiv 2409.00292)](https://arxiv.org/html/2409.00292v2)
- [ToneCraft (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.18/)
- [ARIA (2026)](https://www.opentrain.ai/papers/aria-audio-driven-melody-tone-relation-modeling-for-cantonese-lyric-authoring--arxiv-2610.07902/)
- [LREC 2024 tone–melody lyrics generation](https://aclanthology.org/2024.lrec-main.1252.pdf)
- [SoulX-Singer (arXiv 2602.07803)](https://arxiv.org/html/2602.07803v2)
- [TCSinger 2 (arXiv 2505.14910)](https://arxiv.org/pdf/2505.14910)
- [BiSinger (arXiv 2309.14089)](https://arxiv.org/abs/2309.14089)
- [SingStyle111 (ISMIR 2023)](https://archives.ismir.net/ismir2023/paper/000091.pdf)
- Lecture 10: Cover Song Generation, Chih-Pin Tan (譚至斌), NTU
- 〈Hong Kong〉相关报道：Complex、Hypebeast、Bandwagon
