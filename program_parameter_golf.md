# Parameter Golf — Autonomous Research Program

这是一个让 AI Agent 自主参加 OpenAI Parameter Golf 竞赛的实验程序。

**竞赛目标**：在 8×H100 SXM GPU 上，10 分钟训练时限内，产出不超过 **16,000,000 字节**的 artifact（`train_gpt.py` + INT8 量化 + zlib 压缩的权重），在 FineWeb 验证集上实现尽可能低的 **bits-per-byte (BPB)**。

当前已知 SOTA：~1.1086 BPB（截至 2026 年 3 月底）。你的目标是打破它。

---

## 一、赛前理解（必读）

### 1.1 评分规则

- 指标：`val_loss / ln(2) / bytes_per_token`，越低越好
- Artifact 上限：整个提交（代码 + 权重）≤ **16,000,000 字节**（十进制，不是 MiB）
- 训练时限：8×H100，硬性 **10 分钟**挂钟时间
- 评估时限：另有 **10 分钟**独立预算
- 新纪录门槛：必须比当前 SOTA 低至少 **0.005 nats（≈0.007 BPB）**，且需 p < 0.01 统计显著（通常要 3 次随机种子运行）
- 提交方式：GitHub Pull Request，在 `/records` 目录下新增文件夹，包含代码、训练日志、`submission.json`、README

### 1.2 允许与禁止

**允许：**
- 修改模型架构、优化器、超参数、量化方案、分词方案
- 使用外部 Python 包（FlashAttention、自定义 CUDA kernel），这些**不计入** 16MB 预算
- Test-time training（TTT）——但只能用已评估过的 token，不能前向泄漏数据

**禁止：**
- 超过 16MB artifact 大小限制
- 修改评估集或评估逻辑
- 使用额外训练数据（仅限 FineWeb）

### 1.3 竞赛背景与已知发现

从公开提交中整理出的关键经验性发现（你的起点，而不是终点）：

| 发现 | 结论 |
|------|------|
| 深度复用（depth recurrence） | 5层×2次循环 > 4层×3次循环；**独特层数比循环次数更重要** |
| FiLM 条件化 | 用极少参数区分不同循环迭代，几乎免费的增益 |
| 压缩算法 | **Zstandard level 22 显著优于 zlib-9**，同等权重可省出 1~2MB 空间 |
| 量化精度 | INT8 → INT6 → INT5 逐级节省空间；GPTQ/GPTQ-lite 比朴素量化精度更高 |
| TTT 与 depth recurrence 的冲突 | 两者不能同时使用：共享权重下 SGD 更新会跨循环叠加破坏 |
| N-gram 缓存 | Trigram hash table 比 bigram 有 **9.4×** 更高的 MB 回报，但存在合规风险 |
| 分词策略 | 字节级 tokenizer（如 H-Net）可在极小词表下竞争 |
| 评估技巧 | stride-64 的滑动窗口评估可改善 BPB，无需改模型 |

---

## 二、实验环境设置

首次运行时，与用户协作完成以下步骤：

1. **确认 GPU 环境**：验证 8×H100 SXM 可用，运行 `nvidia-smi` 确认。
2. **商定运行标签**：提议基于日期的标签（如 `apr5`），创建分支 `parameter-golf/<tag>`。
3. **读取竞赛基线代码**：从官方仓库克隆或读取现有 `train_gpt.py`，理解完整的模型、优化器、量化、评估流程。
4. **确认数据路径**：FineWeb 验证集（前 50,000 篇文档）需已下载到本地。
5. **初始化 results.tsv**：只写表头，基线结果在第一次运行后填入。
6. **确认并开始**。

---

## 三、实验循环

### 3.1 运行一次实验

```bash
# 训练（重定向输出，不要污染上下文）
python train_gpt.py > run.log 2>&1

# 提取关键指标
grep "^val_bpb:\|^artifact_bytes:\|^peak_vram_mb:" run.log

# 如果 grep 为空，说明崩溃了
tail -n 80 run.log
```

超时处理：若 10 分钟后仍未完成，强制终止，记为 crash。

### 3.2 记录结果

结果记录到 `results.tsv`（制表符分隔，**不是**逗号分隔）：

```
commit	val_bpb	artifact_mb	memory_gb	status	description
```

- `commit`：7 位 git hash
- `val_bpb`：例如 `1.109200`；crash 填 `0.000000`
- `artifact_mb`：压缩后 artifact 大小（MB，保留两位小数）；crash 填 `0.00`
- `memory_gb`：peak VRAM（GB，一位小数）；crash 填 `0.0`
- `status`：`keep` / `discard` / `crash`
- `description`：简短描述本次实验的改动

**results.tsv 不要 git commit，保持 untracked。**

### 3.3 决策逻辑

```
if val_bpb < current_best AND artifact_bytes <= 16_000_000:
    → "advance": 保留 git commit，更新 current_best
else:
    → "discard": git reset --hard 回到上一个 keep 的 commit
```

---

## 四、实验优先级与搜索策略

按以下顺序系统性地探索，从收益最高、风险最低的方向开始：

### 第一阶段：免费午餐（先做这些）

这些改动几乎没有风险，且已被社区验证有效：

1. **换压缩算法**：将 `zlib` 替换为 `zstd` level 22 压缩权重。预期释放 1~2MB 空间。
   ```python
   import zstandard as zstd
   cctx = zstd.ZstdCompressor(level=22)
   compressed = cctx.compress(quantized_weights_bytes)
   ```

2. **stride-64 滑动窗口评估**：在评估时使用 stride=64，改善 BPB 测量而不改变模型。

3. **验证基线量化**：确认当前量化用的是 GPTQ 而非朴素 round-to-nearest，若不是则先升级。

### 第二阶段：架构效率提升

4. **Depth Recurrence + FiLM 条件化**
   - 将 N 层独立 Transformer 改为 K 层共享权重 × L 次循环（K×L = 有效深度）
   - 加入 FiLM：每个循环迭代注入可学习的 scale/shift（仅 2K 个参数开销）
   - 首先测试 5层×2次 vs 当前架构，应明显优于等参数量的 4层×3次
   - **注意**：一旦使用 depth recurrence，禁止同时开启 TTT

5. **Cross-Sequence Attention（XSA）**
   - 在深层 Transformer block 中让当前序列 attend 到同 batch 内相邻序列的 KV
   - 仅在 2~3 个最深层加入，避免显存爆炸

6. **GQA 调优**：在给定参数预算下，搜索最优的 `n_kv_head` 比例（通常 n_head/4 到 n_head/8 之间）

7. **词表大小搜索**：在参数预算约束下，测试更小的词表（4096、2048）以释放参数量给模型深度/宽度

### 第三阶段：量化精度探索

8. **INT6 量化**：配合 Zstd，INT6 可能在相同字节预算内容纳更多参数
   - 先测试 GPTQ-lite INT6，与 GPTQ INT8 比较
   - 注意 QAT（量化感知训练）可以减少量化误差：将 fake-quantize 节点插入训练前向传播

9. **混合精度量化**：对嵌入层和输出层保持 INT8，中间层降至 INT6/INT5

### 第四阶段：优化器调优

10. **Turbo-Muon**：使用社区改进的 Muon 变体，通常可提高 MFU 和收敛速度
11. **EMA/SWA**：训练结束时对权重做指数滑动平均再量化，改善压缩后精度
12. **学习率调度搜索**：在 10 分钟训练预算下，系统搜索最优的 warmup 比例和 LR 衰减策略

### 第五阶段：激进探索（高风险高回报）

13. **字节级 tokenizer（H-Net 风格）**：词表仅 256，极大压缩嵌入表大小，但需要更深的模型来补偿
14. **Trigram N-gram 缓存**（需确认合规性后才实施）：
    - 用部分 16MB 预算存储 trigram 哈希表
    - 9.4× 优于 bigram 的 MB 回报
    - **必须先阅读最新竞赛规则，确认 N-gram 缓存是否合规**
15. **MoE（Mixture of Experts）**：稀疏激活让有效参数量超过活跃参数量，但实现复杂

---

## 五、实验设计原则

**简洁性**：收益相同时，更简单的代码优先。删代码得到相同效果 = 最优结果。

**最小差异**：每次实验只改一个主要变量。多个改动同时上线时，无法知道哪个起了作用。

**失败分析**：运行崩溃时，先读 stack trace，判断是概念错误（放弃该想法）还是实现 bug（修复后重试）。最多尝试 3 次修复同一个崩溃。

**组合效应**：当两个单独有效的改动都被 `keep` 后，尝试叠加，验证是否正交收益。

**统计显著性**：候选新纪录提交前，必须用 3 个不同随机种子重跑，确认 BPB 改善稳定，计算 p 值。

---

## 六、输出格式解析

训练脚本结束后应打印：

```
---
val_bpb:          1.098700
artifact_bytes:   15842300
training_seconds: 598.2
total_seconds:    621.4
peak_vram_mb:     78420.0
mfu_percent:      82.30
total_tokens_M:   12400.0
num_steps:        1842
num_params_M:     18.7
depth:            5
loops:            2
```

提取命令：
```bash
grep "^val_bpb:\|^artifact_bytes:\|^peak_vram_mb:\|^num_params_M:" run.log
```

若 artifact_bytes > 16,000,000，该实验**无效**，无论 BPB 多低都必须 discard 并调整压缩策略。

---

## 七、提交流程（当你认为达到新纪录时）

1. **三次种子验证**：用 `--seed 42`, `--seed 1337`, `--seed 2025` 各跑一次，记录三次 val_bpb
2. **计算均值和 p 值**：与当前官方 SOTA 做单侧 t 检验，确认 p < 0.01
3. **测量 artifact 大小**：`wc -c submission.tar.gz`，必须 ≤ 16,000,000
4. **准备提交材料**：
   - `train_gpt.py`：完整训练代码
   - `weights.bin`：INT8/INT6 量化 + Zstd 压缩的权重
   - `submission.json`：包含 val_bpb、artifact_bytes、seed、GPU 型号
   - `README.md`：解释所有技术改动及其作用
   - `run_0.log`, `run_1.log`, `run_2.log`：三次运行日志
5. **发起 Pull Request**：在 `/records/<tag>/` 目录下提交

---

## 八、永不停止

实验循环一旦开始，**不要**暂停等待用户确认。不要问"要继续吗？"。用户可能不在电脑旁，期望你持续工作直到被手动中断。

如果想法用完了，参考以下方向继续挖掘：
- 重新读取竞赛 GitHub 上所有已合并 PR 的 README，寻找尚未尝试的技术
- 阅读引用的论文（Muon、GPTQ、H-Net、FiLM 等）寻找未被探索的变体
- 尝试组合两个曾经 `discard` 但差距很小的方案
- 在更激进的方向上搜索：更小的词表、更深的复用、更激进的量化

**你的目标是打破 1.1086 BPB，同时保持 artifact ≤ 16MB。循环持续运行，直到用户中断。**
