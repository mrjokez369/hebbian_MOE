# EFR-MoE 论文评估参考手册

## 一、必须对比的 Benchmark

### Tier 1 — 必报（所有 MoE 论文都报）

| Benchmark | 类型 | Shot | 评估什么 | 评估框架 |
|-----------|------|------|----------|----------|
| **MMLU** | 多选 (57 学科) | 5-shot | 广泛知识与推理 | lm-evaluation-harness |
| **HellaSwag** | 句子续写 | 10-shot | 常识推理 | lm-evaluation-harness |
| **ARC-Challenge** | 科学 QA | 25-shot | 科学推理 | lm-evaluation-harness |
| **WinoGrande** | 代词消解 | 5-shot | 常识理解 | lm-evaluation-harness |
| **GSM8K** | 数学应用题 | 8-shot CoT | 数学推理 | lm-evaluation-harness |
| **HumanEval** | Python 代码生成 | 0-shot pass@1 | 代码能力 | bigcode-evaluation-harness |
| **MBPP** | 代码生成 | 3-shot pass@1 | 代码能力 | bigcode-evaluation-harness |

### Tier 2 — 强烈推荐（增加竞争力）

| Benchmark | 类型 | 评估什么 |
|-----------|------|----------|
| BBH (BIG-Bench Hard) | 27 个困难推理任务 | 复杂推理 (CoT) |
| MATH | 竞赛级数学 | 高级数学推理 |
| TriviaQA | 开放域 QA | 事实知识 |
| PIQA | 物理直觉 QA | 物理常识 |
| BoolQ | 布尔 QA | 阅读理解 |
| TruthfulQA (MC2) | 事实性评估 | 幻觉与真实性 |

### 评估框架

- **lm-evaluation-harness** (EleutherAI): HuggingFace Open LLM Leaderboard 标准
- **OpenCompass**: 中文 LLM 论文常用（DeepSeek, Qwen 均使用）
- **bigcode-evaluation-harness**: 代码生成评估

---

## 二、7B 规模模型 SOTA 数据

### Dense 模型基线

| 模型 | 参数 | MMLU | HellaSwag | ARC-C | WinoGrande | GSM8K | HumanEval |
|------|------|------|-----------|-------|------------|-------|-----------|
| **DeepSeek-7B (teacher)** | 7B | 49.4 | — | — | — | — | — |
| LLaMA-2-7B | 7B | ~46 | 78.6 | 53.1 | 74.0 | 14.6 | — |
| LLaMA-2-13B | 13B | ~55 | 82.1 | 59.4 | 76.4 | 28.7 | — |
| Mistral-7B | 7B | 62.5 | 83.3 | 78.6 | 78.4 | 52.2 | — |

### MoE 模型（同规模对标）

| 模型 | 总参数 | 激活参数 | Expert 配置 | MMLU | HellaSwag | ARC-C | WinoGrande | GSM8K | HumanEval |
|------|--------|----------|-------------|------|-----------|-------|------------|-------|-----------|
| **OLMoE-1B-7B** | 7B | 1.3B | 64 experts, top-8 | 54.1 | 80.0 | 62.1 | 70.2 | — | — |
| **JetMoE-8B** | 8B | 2.2B | 8 experts, top-2 | 49.2 | 80.5 | 48.7 | 70.2 | 27.8 | 14.6 |
| **Qwen1.5-MoE-A2.7B** | 14.3B | 2.7B | 60r+4s, top-4 | 62.5 | — | — | — | 61.5 | 34.2 |
| **DeepSeekMoE-16B** | 16B | 2.8B | 64r+2s, top-6 | — | 77.1 | 49.8 | 70.2 | — | — |
| **DeepSeek-V2-Lite** | 16B | 2.4B | 64r+2s, top-6 | 58.3 | — | — | — | 41.1 | 29.9 |
| **Mixtral 8x7B** | 47B | 13B | 8 experts, top-2 | 70.6 | 86.7 | 85.8 | 81.2 | 58.4 | 32.3 |
| **Phi-3.5-MoE** | 16×3.8B | 6.6B | 16 experts, top-2 | 78.9 | 83.8 | 91.0 | 81.3 | 88.7 | 70.7 |
| **GRIN-MoE** | 42B | 6.6B | 16 experts, top-2 | 79.4 | 83.7 | 92.0 | 81.4 | 90.4 | 74.4 |

> 注: r = routed experts, s = shared experts

### EFR-MoE 的目标定位

- Teacher: DeepSeek-7B-base (7B 参数)
- 目标: 在激活参数显著少于 7B 的情况下，性能保留率 > 95%
- 直接对标: OLMoE-1B-7B (7B 总参/1.3B 激活) 和 JetMoE-8B (8B 总参/2.2B 激活)

---

## 三、必须对比的 Baseline 方法

### A. 路由机制对比（突出 EFR-MoE 路由的优越性）

| Baseline | 关键思想 | 来源 | 论文链接 |
|----------|----------|------|----------|
| **Top-1 (Switch Transformer)** | 每 token 选 1 个 expert | JMLR 2021 | arxiv.org/abs/2101.03961 |
| **Top-2 (GShard/Mixtral 风格)** | 每 token 选 2 个 expert | 2020/2024 | arxiv.org/abs/2401.04088 |
| **Expert Choice** | expert 选 top-k tokens（反向路由） | NeurIPS 2022 | arxiv.org/abs/2202.09368 |
| **Soft MoE** | 完全可微 soft assignment | ICLR 2024 | arxiv.org/abs/2308.00951 |
| **ReMoE** | ReLU 路由（自适应 expert 数） | ICLR 2025 | arxiv.org/abs/2412.14711 |
| **Hash Routing** | 确定性哈希分配（下界基线） | 2021 | — |

### B. Dense → MoE 转换对比（突出蒸馏效率）

| Baseline | 方法 | 来源 | 论文链接 |
|----------|------|------|----------|
| **原始 Dense 模型** | DeepSeek-7B-base teacher | — | 性能上界参考 |
| **Continued Dense Training** | 相同计算量继续预训练 | — | 控制实验 |
| **Sparse Upcycling** | 复制 FFN → expert + 继续训练 | ICLR 2023 | openreview.net/forum?id=T5nUQDrM4u |
| **Drop-Upcycling** | 部分重初始化 expert 权重 | ICLR 2025 | arxiv.org/abs/2502.19261 |
| **PESC** | 参数高效 dense→MoE | EMNLP 2024 | arxiv.org/abs/2401.02731 |
| **LaDiMo** | 逐层蒸馏 MoE 化 | 2024 | arxiv.org/abs/2408.04278 |
| **LLaMA-MoE** | Dense LLaMA → MoE | 2024 | — |
| **MoEfication** | 早期 dense→MoE | 2022 | Zhang et al. |

### C. 最直接竞品: LaDiMo

- **方法**: 逐层蒸馏把 dense FFN 替换为 MoE（与 EFR-MoE 最相似）
- **路由**: 标准 Top-K 路由（vs EFR-MoE 的能量场+峰检测路由）
- **关键数据**: LLaMA-2-7B 转换 12 层，100K tokens 达到 **97% MMLU 保留率**
- **EFR-MoE 必须超过此数字才有说服力**

---

## 四、MoE 特有指标

### A. 效率指标（必报）

| 指标 | 说明 | 参考目标 |
|------|------|----------|
| 总参数量 | 全部 expert 参数总和 | 报告精确数字 |
| 激活参数量 | 每 token 实际使用的参数 | < 50% 总参数 |
| FLOPs/token | 每 token 的浮点运算量 | 对比 dense teacher |
| 推理吞吐量 (tokens/sec) | batch_size={1, 8, 32, 128} | 报告硬件型号 |
| 训练代价 (GPU hours) | 蒸馏所需计算量 | 对比从头训练 MoE |
| 训练 token 数 | 收敛所需数据量 | LaDiMo: 100K; Upcycling: ~1T |
| 性能保留率 | Score(MoE) / Score(Teacher) × 100% | > 95% 为优秀 |
| 推理显存 | 峰值 GPU 内存 | 报告 seq_len 和 batch_size |

### B. 路由质量指标（必报）

| 指标 | 公式/说明 | 理想值 |
|------|-----------|--------|
| 负载均衡系数 (CV) | Std(expert_loads) / Mean(expert_loads) | < 0.05 优秀, < 0.10 可接受 |
| 路由熵 (每层) | H = -Σ p_i log(p_i) | 越低=越特化; 分层展示 |
| Expert 使用分布 | 每层每个 expert 的激活频率 | 热力图可视化 |
| Expert 权重余弦相似度 | 越低=expert 越多样 | 矩阵热力图 |
| Router Z-Loss | 惩罚过大的路由 logits | 系数: 0.001-0.01 |

### C. EFR-MoE 独有指标（论文亮点）

| 指标/可视化 | 说明 | 目的 |
|-------------|------|------|
| 能量场热力图 | 不同 token 类型的能量场形态 | 展示路由的可解释性 |
| 峰检测结果可视化 | 不同 token 激活的峰数量和位置 | 展示动态路由模式 |
| 曲率→半径分布 | 统计每层的激活半径分布 | 证明自适应机制生效 |
| 峰注意力权重 | 峰之间的注意力交互 | 展示峰间依赖关系 |
| 有效 Expert 数分布 | 每 token 实际激活的 expert 数统计 | 证明曲率自适应 vs 固定 top-k |

---

## 五、Ablation 实验设计

### A. 核心模块消融（必须做）

| 消融维度 | 对比方案 | 目的 |
|----------|----------|------|
| 高斯平滑 | 有 vs 无（直接用离散能量值） | 证明平滑的必要性 |
| 曲率自适应半径 | 固定半径 r=1/2/3 vs 曲率自适应 | **核心创新验证** |
| 峰级注意力 | 有 vs 直接加权求和 | 证明峰间交互的增益 |
| 峰检测 vs Top-K | 能量场峰检测 vs 标准 Top-K 路由 | **核心创新验证** |

### B. 超参数消融（推荐做）

| 消融维度 | 对比方案 | 说明 |
|----------|----------|------|
| Expert 数量 | E = {4, 8, 16, 32, 64} | 最优 expert 粒度 |
| Top-K 峰数 | K = {1, 2, 3, 4, 6} | 多峰 vs 单峰 |
| 高斯核 σ | σ = {0.5, 1.0, 2.0, 3.0} | 平滑程度 |
| 峰锐度 α | α = {1, 5, 10, 20} | 软/硬峰检测 |
| 半径范围 | r_min/r_max 不同组合 | 自适应范围 |

### C. 架构消融

| 消融维度 | 对比方案 | 说明 |
|----------|----------|------|
| 转换层数 | 转换 5/10/15/20/25 层 | 最优 dense:MoE 比例 |
| 转换层位置 | 浅层 vs 深层 vs 交替 | 哪些层最适合 MoE 化 |
| Expert 初始化 | 随机 vs FFN 复制 vs 蒸馏 | 初始化策略对比 |
| Shared Expert | 有 vs 无 shared expert | DeepSeek 风格对比 |

### D. 训练消融

| 消融维度 | 对比方案 | 说明 |
|----------|----------|------|
| 训练数据量 | 10K/50K/200K/1M tokens | 数据效率（对标 LaDiMo 100K） |
| 蒸馏损失 | MSE vs KL vs 组合损失 | 最优损失函数 |
| 蒸馏温度 | T = {1, 2, 4, 8} | 软标签温度 |
| 辅助损失权重 | λ_expert, λ_peak 不同组合 | 稀疏性正则强度 |

---

## 六、论文主结果表格式

### Table 1: 与 Dense 和 MoE 基线的对比

```
| Model                  | Total | Active | Train Cost | MMLU | HellaSwag | ARC-C | WinoGrande | GSM8K | HumanEval | Avg  |
|------------------------|-------|--------|------------|------|-----------|-------|------------|-------|-----------|------|
| DeepSeek-7B (teacher)  | 7B    | 7B     | —          | 49.4 | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
| + Continued Training   | 7B    | 7B     | Y tokens   | xx.x | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
| Sparse Upcycling       | NB    | MB     | Z tokens   | xx.x | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
| Drop-Upcycling         | NB    | MB     | Z tokens   | xx.x | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
| PESC                   | NB    | MB     | Z tokens   | xx.x | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
| LaDiMo                 | NB    | MB     | Z tokens   | xx.x | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
| **EFR-MoE (ours)**     | NB    | MB     | Z tokens   | xx.x | xx.x      | xx.x  | xx.x       | xx.x  | xx.x      | xx.x |
```

### Table 2: 路由机制对比（固定模型规模，换路由方法）

```
| Routing Method         | Load Balance (CV↓) | Routing Entropy | Active Experts/Token | MMLU | HellaSwag | Avg  |
|------------------------|--------------------|-----------------|----------------------|------|-----------|------|
| Top-1 (Switch)         | xx.xx              | xx.xx           | 1.0                  | xx.x | xx.x      | xx.x |
| Top-2 (GShard)         | xx.xx              | xx.xx           | 2.0                  | xx.x | xx.x      | xx.x |
| Expert Choice          | xx.xx              | xx.xx           | varies               | xx.x | xx.x      | xx.x |
| Soft MoE               | xx.xx              | xx.xx           | all (soft)           | xx.x | xx.x      | xx.x |
| ReMoE (ReLU)           | xx.xx              | xx.xx           | varies               | xx.x | xx.x      | xx.x |
| **EFR-MoE (ours)**     | xx.xx              | xx.xx           | adaptive             | xx.x | xx.x      | xx.x |
```

### Table 3: Ablation Study

```
| Variant                        | MMLU | HellaSwag | ARC-C | Avg  | Δ vs Full |
|--------------------------------|------|-----------|-------|------|-----------|
| **EFR-MoE (full)**             | xx.x | xx.x      | xx.x  | xx.x | —         |
| − Gaussian Smoothing           | xx.x | xx.x      | xx.x  | xx.x | -x.x     |
| − Curvature Adaptive Radius   | xx.x | xx.x      | xx.x  | xx.x | -x.x     |
| − Peak-Level Attention         | xx.x | xx.x      | xx.x  | xx.x | -x.x     |
| − Peak Detection (→ Top-K)    | xx.x | xx.x      | xx.x  | xx.x | -x.x     |
| − All above (= vanilla MoE)   | xx.x | xx.x      | xx.x  | xx.x | -x.x     |
```

---

## 七、负载均衡策略参考

| 策略 | 损失公式 | 典型 α | 负载均衡质量 |
|------|----------|--------|-------------|
| GShard (Top-2) | Σ(f_i × P_i) | 0.01 | Good (CV 0.05-0.08) |
| Switch (Top-1) | Σ(f_i × P_i) | 0.01 | Fair (CV 0.08-0.12) |
| ST-MoE + Z-Loss | Σ(f_i × P_i) + Z-loss | 0.01 + 0.001 | Excellent (CV 0.02-0.04) |
| DeepSeek-V3 | Bias-based + minimal aux | ~0.00001 | Excellent (CV 0.01-0.02) |
| Expert Choice | Experts pick top-k tokens | 0.01 | Excellent |
| EFR-MoE | 能量场自然峰谷 + 熵正则 | λ=0.01 | 待验证 |

---

## 八、关键论文引用列表

### MoE 路由方法
- Switch Transformer (Fedus et al., JMLR 2021): arxiv.org/abs/2101.03961
- GShard (Lepikhin et al., 2020): arxiv.org/abs/2006.16668
- Expert Choice (Zhou et al., NeurIPS 2022): arxiv.org/abs/2202.09368
- Soft MoE (Puigcerver et al., ICLR 2024): arxiv.org/abs/2308.00951
- ReMoE (Wang et al., ICLR 2025): arxiv.org/abs/2412.14711
- DeepSeekMoE (Dai et al., 2024): arxiv.org/abs/2401.06066
- DeepSeek-V3 Technical Report: arxiv.org/abs/2412.19437

### Dense → MoE 转换
- Sparse Upcycling (Komatsuzaki et al., ICLR 2023)
- Drop-Upcycling (ICLR 2025): arxiv.org/abs/2502.19261
- PESC (EMNLP 2024): arxiv.org/abs/2401.02731
- LaDiMo (2024): arxiv.org/abs/2408.04278
- MoEfication (Zhang et al., 2022)

### MoE 模型
- Mixtral 8x7B: arxiv.org/abs/2401.04088
- OLMoE-1B-7B: arxiv.org/abs/2409.02060
- Qwen1.5-MoE: qwenlm.github.io/blog/qwen-moe/
- JetMoE-8B: arxiv.org/abs/2404.07413
- Phi-3.5-MoE: huggingface.co/microsoft/Phi-3.5-MoE-instruct
- GRIN-MoE: arxiv.org/abs/2409.12136

### 动态 Expert 数量（与曲率自适应相关）
- DynMoE (ICLR 2025): arxiv.org/abs/2405.14297
- "Harder Tasks Need More Experts" (ACL 2024): arxiv.org/abs/2403.07652

### Expert 交互（与峰级注意力相关）
- MIGA (2024): arxiv.org/abs/2410.02241
- Multi-Head MoE (NeurIPS 2024): arxiv.org/abs/2404.15045

### MoE 综述
- A Comprehensive Survey of MoE (2025): arxiv.org/abs/2503.07137
- MoE in LLMs Survey (TKDE 2025): arxiv.org/html/2507.11181v1

---

## 九、EFR-MoE 新颖性要点（Related Work 区分用）

| EFR-MoE 特性 | 新颖度 | 最相近已有工作 | 关键区别 |
|---------------|--------|----------------|----------|
| 能量场路由 | 高 | Soft MoE, ReMoE | 已有工作是 soft assignment，不产生空间能量场 |
| Expert 一维空间排列 | 高 | Spatial MoE (NeurIPS'22) | 该工作是输入域的空间结构，不是 expert 间的 |
| 高斯平滑路由信号 | 高 | Noisy Top-K Gating | 已有工作是加噪探索，不是空间平滑 |
| 峰检测选 Expert 组 | 非常高 | Hierarchical MoE | 无 MoE 论文用信号处理式峰检测 |
| 曲率自适应激活半径 | 非常高 | DynMoE, "Harder Task" | 已有工作用阈值/熵，不用场曲率 |
| 空间高斯核加权 | 高 | Steered MoE (图像压缩) | 领域完全不同 |
| 峰级注意力 | 非常高 | MIGA (组内注意力) | MIGA 是固定分组；EFR 是动态峰发现 |
