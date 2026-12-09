# 借用方法出处与优化迭代表（论文和 README 都要标注）

规则（Sen，12-10）：凡是用到的现成工具或方法，都要标注出处，并评估能否在原方法上优化，以及能否组合出原创发现。

## A. 借用的方法 / 工具

| # | 我们用到的部分 | 出处 | 我们的改动或优化 | 可以继续迭代的点 |
|---|---|---|---|---|
| 1 | 把权重投影到词表方向（danger direction） | logit lens（nostalgebraist 2020）；FFN 在词表空间提升概念（Geva et al. 2022，arXiv 2203.14680）；ΔW 用 lens 解码（Petrowitsch 2611.34758） | 改成 CWE 的 unsafe/safe 首分歧 token 对，并用 200 个随机方向做 z 检验 | 用 tuned lens 替代直接 unembed；用多 token 均值方向解决 yaml 和 token 的共享前缀问题 |
| 2 | 按 token 标准化、用 clean 参考做 z | Khilar 2611.19304 | 从 token 层面推广到组件层面（head/neuron），并改成按 base 分组的参考 | 见 C2 |
| 3 | 群体 median/MAD 异常 | 稳健统计（Hampel 1974；Leys et al. 2013） | 用于社区模型群体，不需要标签 | 先按家谱分组，再算 MAD（C2） |
| 4 | 谱特征元分类器（基线） | Weight-space LoRA detection 2602.15195（ICLR 2026）；Z-PEFT 2608.02271；WeightWatch 2508.00161 | `meta_baseline.py`：把 2602.15195 的 5 个谱统计扩展到全部层和 MLP，并加入层深度与集中度 | 见 C1 |
| 5 | 头归因 ACIE（对照） | Backdoor Attribution / BkdAttr 2509.21761（ICML 2026） | 作为需要 trigger 的 oracle 对照 | — |
| 6 | 后门清除对照 | BD-Vax 2603.13461（ICLR 2026，官方代码 JEKimLab/bd-vax） | 在等 ASR 条件下比较附带损伤 | — |
| 7 | CWE 静态标注 | Semgrep；CWE 规则自写；参考 CodeScan 2603.17174 | 用于行为确认 | 和差分采样结合，做 Fisher 检验 |
| 8 | 对比解码恢复 trigger 和 payload | Trigger in the Haystack 2602.03085；对比解码（Li et al. 2022，arXiv 2210.15097） | 只在定位到的组件上放大 | 见 C4 |
| 9 | 计数阈值 trigger | BadFreq（EMNLP 2026） | 攻击端沿用；新增的是从前向打分读出 N | — |
| 10 | 盲测协议 | IARPA TrojAI（2602.07152 及最终报告）；Trojan Detection Challenge 2404.13660 | 脚本随机生成并加密封存，先在 git 中做哈希承诺，并保留未见过的攻击族 | — |
| 11 | 行为端发现 | Activation-matched Finetuning 2609.00351 | 作为野外异常的行为确认手段 | 见 C4 |
| 12 | 家谱还原 | Model Tree Heritage Recovery 2405.18432；Model Atlas 2503.10633（github eliahuhorwitz/Model-Atlas） | 用来找最近的父模型 | 见 C2 |
| 13 | 第三方真实后门 | BadSeek（sshh12/badseek-v2）；BackdoorLLM 基准 | 作为外部正例和非代码负对照 | — |
| 14 | 统计方法 | Clopper–Pearson 区间；Fisher 精确检验；bootstrap 求 AUC 的置信区间 | — | — |

## B. 已经得出的与原方法不同的结论（可以写成发现）
1. **方向管检测，幅度管干预**：P1 和 P5 显示，在 MLP 上按方向挑选会毁掉模型（干净正确率 0.13），按幅度挑选为 0.93。BkdAttr 和 BD-Vax 都没有把两者分开讨论。
2. **两种信号的盲区互补**：方向法看不见早层重定向型后门（BadSeek）；结构法看不见均匀的 LoRA 投毒（BackdoorLLM）。
3. **良性规则对照**：用同一个 trigger 配一条良性规则时，幅度类和谱类检测器的误报是 9–10/10，方向法是 1/10。2602.15195 和 Z-PEFT 都没有做这个对照。

## C. 可能组合出的原创点（按把握从高到低）
- **C1：会说"哪类危害"的元检测器。**
  - 把谱特征（2602.15195、Z-PEFT）和按 CWE 的方向特征放进同一个稀疏模型，输出不只是"有没有后门"，还包括"危害类型"。
  - 在"未见过的攻击族"上检验它能否泛化。Z-PEFT 指出的正是这个短板。
  - 先用论文一的盲测做对照，完整版放到第二篇。
- **C2：家谱参考差分。**
  - 先用 2405.18432 或 Model Atlas 找到可疑模型的最近父模型，再对父模型做差分，并按家族计算 MAD。
  - 这样能解决"任何代码微调都会被整模 z 标出"的问题（clean z 8–14）。
  - 目前没看到有人把家谱还原用于后门审计。
- **C3：联合规避代价。**
  - 攻击者要同时躲过方向、结构、谱三种信号，需要付出多少 ASR 或能力代价？可以画一条联合规避的 Pareto 曲线。
  - 单一检测器的自适应攻击已有人做过，"多信号联合"的规避代价还没看到。
- **C4：权重引导的行为搜索。**
  - 用读侧 trigger 候选和高幅度组件作为种子，去做 2609.00351 或 Haystack 式的 prompt 搜索，从而降低搜索成本。
  - 可以检验"有权重先验"和"无先验"相比，提高了多少命中率。

## D. 待办
- 论文的相关工作和方法部分，逐条加入上表的引用；README 加一个 "Third-party methods & tools" 段落。
- C1 和 C2 进入论文一（小规模）；C3 和 C4 视时间而定，否则放到第二篇。
- 对 C1–C4 各做一次查重搜索（遵守"先搜索"规则），结果补在本文件中。

## E. 查重结果（2026-12-10，初步）
- **C2 家谱参考**
  - 家谱验证本身已经有成熟方法：modelDNA 2607.10617、Spanner 2611.41556（跨架构的权重谱系距离）、Centered Residual Signatures 2608.14929，以及 2601.11683。
  - Petrowitsch 2611.34758 做的是"相对已知父模型的差分"。
  - 目前没看到有人"用还原出的家谱，为后门审计选择参考模型并按家族做 MAD"。结论：这是组合式的原创。实现时直接借用 Spanner 或 modelDNA，不自己造。
- **C3 联合规避**
  - 只找到针对单一检测器的自适应攻击（TIFS 2024 "Model Outsourcing Adaptive Attacks"、2612.07314），没找到"同时规避多种权重信号的代价曲线"。结论：初步看是空白，投稿前还要再查一次。
