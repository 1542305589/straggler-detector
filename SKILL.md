---
name: straggler-detector
description: Joint multi-class slow-node (straggler) detection across compute, collective/PP communication, Host, and memcpy metrics for levelnone/level0/level1/cluster data. Self-contained (no msprof-analyze dependency); covers levelnone and level0/cluster data that msprof-analyze cannot parse, plus PP wait, memcpy, and verl colocate (training/rollout). Use as a first-pass triage when the fault category is unknown; hand off to specialized skills for deep dive. Do not use for pure fast/slow-rank sorting, pure communication-bandwidth analysis, CPU binding, or scheduling root-cause analysis; prefer ascend-cluster-fast-slow-rank-detector / ascend-communication-analysis for those. Only supports the data levels/formats implemented here; data outside this skill's implementation is not covered.
---

# straggler-detector

Slow Node Detection 算法，用于检测 AI 训练/推理集群中的慢节点（亚健康检测）。

本 skill 自带完整可运行代码包（本目录下的 `*.py`）：**Python 3.8+，仅标准库**
（`sqlite3` / `csv` / `json` / `os` / `logging` / `math` / `random`），无第三方依赖、不需要编译。

## 触发条件

用户通常用**自然语言**描述问题（例如「部分卡明显偏慢、step 耗时变高，看看是哪里拖慢了性能」），
**不需要用户自己写代码或敲命令**——由 agent 识别意图后按本文件的流程执行。

## 检测结论（自然语言）

- 检测结束后**直接在控制台输出**结论文本（不落盘）：按 `1、计算类 / 2、通信类 / 3、Host侧 / 4、内存搬运类`
  输出，括号内为 `劣化程度 - 1` 的百分数（`pp_comm` 例外，直接是等待占比百分数）；计算类每个指标超过 3 张卡时也取 TOP3；通信类分“慢通信卡 / 慢通信域 / 慢链路 / PP点对点通信等待”，慢通信卡带通信域名（如 `tp Rank6`），各取 TOP3 故障点；
  若异常来自 JSON 中带 `note` 的指标，同时打印该 `note`。
- 链路级检测（`comm_link`）命中时，通信类小节会多一段 `慢链路：<链路>(<劣化>%)…` 及一行 `说明：`：按桶的 median/MAD 算 z，阈值 = 自适应 z(n) × comm 阈值，劣化指数 = 桶中位 / 最差带宽。
- 结论开头会打印一行 `说明：`，解释括号内百分数的含义（相对基线的劣化比例，即 `劣化程度 − 1`；`pp_comm` 为等待时间占会话时长的比例）。
- `level1` / `cluster` 的通信类有异常时会附带一行 `说明：`：慢通信卡为**组内检测**，表示该卡带宽相对同组其他 rank 较低；慢通信域为**组间检测**，表示该组有效带宽相比其他组更低。
- 该数据级别未参与检测的类别，在对应小节输出 `未评估（原因）`，**不得写成 `无`**（`无` 只表示已检测且未发现异常）。
- 若某类指标**数据缺失**（op_metric CSV 缺失/为空、缺少 `PP_WaitGap` 列等），对应小节输出 `未评估（数据缺失：…）`，并在汇总表后注明缺失的 rank；派生缓存不完整时会先自动重建（见「重要注意事项」），只有源数据也不可用、无法重建时才以非零码退出，禁止输出「无异常」。
- **最终回答里必须原样引用控制台输出的结论**，逐字照抄（含括号里的基线 rank 列表），
  **禁止改写、精简、换说法，禁止补充结论里没有的解释或推断**。
- **禁止**提 `verdict`、`rule_id`、置信度、检测组判定逻辑等内部概念。
- **结论必须放进 ```text 代码块里原样输出**：`tp[6]`、`tp[0,1,2,3]` 这类方括号在
  Markdown 里会被当成引用式链接而**整段不显示**，包在代码块里才能完整呈现。
- **禁止**自行添加数据级别限制。特别地：level0 的通信带宽是 `COMMUNICATION_OP` **粗算**的
  （跨 rank 对齐取组内最短时长 / no-align 取前 10% 均值），**不要说成"未评估"或"没有带宽数据"**。
  控制台怎么输出，你就怎么说；它没写的，不要补。

## 检测的指标

| 类别 | 指标列 | 检测方式 |
|---|---|---|
| `comm` | `{domain}_{opType}_{count}`（带宽） | 带宽聚类（min 方向，多 opType 交叉验证） |
| `comm_link` | 链路矩阵（`CommAnalyzerMatrix` / `ClusterCommunicationMatrix`） | 链路级检测：按桶（domain、算子、transport、包大小、是否域内）median/MAD 算 z，阈值 = 自适应 z(n) × `comm` 阈值；覆盖集合通信 + P2P（send/receive）链路 |
| `pp_comm` | `PP_WaitGap`（点对点结束→下一次集合通信结束间隔） | 比较域（TP>CP>DP）内逐 rank，(组内最大−本值)/会话 > 5%；按 PP 通信组上报（取组内最大） |
| `KERNEL_AICORE` | `KERNEL_AICORE` | 检测组内 + 通用算法 |
| `kernel_aivec` | `KERNEL_AIVEC` | 检测组内 + 通用算法 |
| `memcpy_async` | `MEMCPY_ASYNC` | 检测组内 + 通用算法 |
| `cpu` | `ZP_Host` | 节点对齐 + 通用算法 |

> 数据级别影响检测范围：`level0`/`level1` 做全部 6 类；`levelnone`（TASK 仅 `MsTx`，无计算/搬运算子）跳过 `KERNEL_AICORE`/`kernel_aivec`/`memcpy_async`；`cluster` 单文件评估 `comm` + `computing_load`（ClusterStepTraceTime.computing 聚合值，仅混合负载粗筛）+ `cpu`（ClusterStepTraceTime.free，Host 级 stall 粗筛）。`level1` / `cluster` 若存在链路矩阵表（`CommAnalyzerMatrix` / `ClusterCommunicationMatrix`），`comm` 走链路级检测（结果写入 `comm_link`），否则回退两级带宽口径。慢计算需原始 `KERNEL_AICORE`/`KERNEL_AIVEC` 复核。

**数据级别**（自动识别，决定 `comm` 的口径与检测范围）：

| 级别 | 触发条件 | 检测范围 |
|------|----------|----------|
| `level0` | 目录；`ascend_pytorch_profiler_*.db` 的 `TASK.taskType` 含 `KERNEL_AICORE`/`KERNEL_AIVEC`/`MEMCPY_ASYNC` | 全部 6 类 |
| `levelnone` | 目录；`TASK.taskType` 仅 `MsTx`（无计算/搬运算子） | 跳过 `KERNEL_AICORE`/`kernel_aivec`/`memcpy_async`；其余照跑 |
| `level1` | profiler db 同目录有 `analysis.db` 且含 `CommAnalyzerBandwidth` 带宽 | 6 类；`comm` 优先链路级（`CommAnalyzerMatrix`），否则两级带宽口径；跳过 `pp_comm` |
| `cluster` | `path` 是单文件 db，含 `CommunicationGroupMapping` 与 `ClusterCommunicationBandwidth` | `comm`（优先链路级 `ClusterCommunicationMatrix`，否则两级带宽口径）+ `computing_load`（混合负载粗筛）+ `cpu`（Host 级 stall 粗筛） |

## 使用方法

### 代码位置与运行方式

可执行代码全部在 **`scripts/`** 下。命令形式：

```bash
cd <本 skill 目录>          # SKILL.md 所在目录
python scripts/main.py path=/path/to/data compute=1.3 memcpy=2.5 cpu=2.5 comm=1.3 pp_comm=5 clean=ask
# 可选：追加 no-align 关闭慢通信带宽的跨 rank 对齐
```

agent 调用时使用本 skill 自身的目录，**不要写死任何绝对路径**；也可以直接给脚本完整路径（`python <本 skill 目录>/scripts/main.py ...`），无需先 `cd`。

### 命令行执行

```bash
python scripts/main.py path=/path/to/data compute=1.3 memcpy=2.5 cpu=2.5 comm=1.3 pp_comm=5 clean=ask
```

参数说明：
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `path` | 数据目录，或 cluster db 单文件（文件名不限，含 `CommunicationGroupMapping`/`ClusterCommunicationBandwidth` 表即可）（必需） | - |
| `compute` | 计算类阈值（KERNEL_AICORE / kernel_aivec） | 1.3 |
| `memcpy` | 内存搬运类阈值（MEMCPY_ASYNC） | 2.5 |
| `cpu` | CPU 类阈值（cpu / ZP_Host / cluster free） | 2.5 |
| `comm` | 通信阈值（**只作用于 comm，集合通信 + P2P 链路**） | 1.3 |
| `pp_comm` | PP 点对点通信等待占比阈值（百分比，只作用于 pp_comm） | 5 |
| `clean` | `yes`/`no`/`ask`：是否清理中间数据并重新解析 | `ask` |
| `no-align` | 关闭慢通信带宽的跨 rank 对齐（裸参，或 `no-align=true`） | 关（跨 rank 对齐） |

（`pp_comm` 仅在 `levelnone` / `level0` 询问。）

### 作为 Python 模块调用

```python
import main
result = main.run_detection("/path/to/data", compute=1.3, memcpy=2.5, cpu=2.5, comm=1.3, clean="ask", no_align=False)
```

## 执行规则（重要）

### 能力边界：只输出本 skill 的检测结论

本 skill 的**唯一产出**是：检测结果表（逐类别汇总表）、结论层生成的自然语言、产物绝对路径。回答中不得出现这三样之外的分析。

**必须遵守：**

- **禁止越界分析**：不要做根因推断、优化建议、参数/配置调优、代码或框架层面的诊断（例如「可能是 NCCL 配置问题」「建议调大 batch size」「建议调整 TP 并行度」「检查网卡 / 绑核」等）。这些都不属于本 skill 的能力范围，不得以本 skill 的结论形式输出。
- **未检出异常时如实回答**：直接说「未检出异常」，并只补充本次**未评估**的部分（哪类指标未参与、哪个数据级别缺什么数据）。**即使使用者强调「确实变慢了」**，也不得据此自行分析、猜测或编造原因，更不得为了给出结论而虚构异常项。
- **使用者追问原因时**：回答只限三件事——本 skill 覆盖哪些指标、本次数据缺什么、补充什么数据（或换哪个数据级别）才能进一步评估。不要用外部经验替本 skill 下结论。
- **不得篡改检测层输出**：数值与判定以检测结果为准；不得把「未评估」表述为「正常」。
- **不得混入外部结论**：使用者提供的外部判断、其他工具的结果，不要与本 skill 的结论混在一起表述。

### 必须在执行前询问用户

每次执行检测前，**必须依次询问以下参数**，等用户明确答复后再执行，**禁止跳过询问环节**：

1. **检测阈值**（共 5 项：`compute` / `memcpy` / `cpu` / `comm` / `pp_comm`，按数据级别询问其中几项）——**逐个询问**（一次只问一个阈值，禁止把多个阈值合成一个问题）：
   - 计算类阈值 `compute`（作用于 KERNEL_AICORE / kernel_aivec；`cluster` 级别用于 computing_load），固定候选：`1.3`（默认）
   - 内存搬运类阈值 `memcpy`（作用于 MEMCPY_ASYNC），固定候选：`2.5`（默认）
   - CPU 类阈值 `cpu`（作用于 cpu（ZP_Host）；`cluster` 级别用于 cpu（free）），固定候选：`2.5`（默认）
   - （`io` 为旧参数名：若只给 `io`，则同时作为 `memcpy` 与 `cpu` 的默认值）
   - 通信阈值 `comm`（**只作用于 comm，不含 pp_comm；覆盖集合通信 + P2P（send/receive）链路**），固定候选：`1.3`（默认）
     - **询问文案必须写明作用域**（根据数据级别/表选择）：
       - `level1` / `cluster` 且含 Matrix 表（ClusterCommunicationMatrix / CommAnalyzerMatrix）→ 问「通信阈值 comm（**链路级检测：链路级判定阈值 = 按桶样本量 n 自适应的 z 阈值 × comm，覆盖集合通信 + P2P（send/receive）链路**，默认 1.3）」
       - 无 Matrix 表（回退两级带宽口径）或 `levelnone` / `level0` → 问「集合通信带宽阈值 comm（**集合通信带宽检测**，默认 1.3）」
     - **候选值恒定 `1.3`**；不要只写「集合通信阈值 comm」而不说明作用域（链路级检测同时覆盖集合通信与 P2P 链路）。
   - PP 点对点通信等待占比阈值 `pp_comm`（作用于 pp_comm，单位是百分比），固定候选：
     `5`（默认）/ `10` / `15`
   - **候选项必须恒定**：同一阈值每次询问展示的候选项完全一致，不要临时增删变化。
   - **不要自行添加「其他」选项**：询问工具自带「输入其他内容」，自定义值走它即可。
   - 用户给出数值后，命令中加 `compute=<值> memcpy=<值> cpu=<值> comm=<值> pp_comm=<百分比>`。
   - **按数据级别决定问哪几组**：
     - `cluster`（单文件 db）问 `compute` + `cpu` + `comm`（不做 pp_comm 检测，**不要问**；cluster 无 MEMCPY_ASYNC，不问 memcpy）；
     - `levelnone`（TASK 仅 MsTx）问 `cpu` + `comm` + `pp_comm`（计算类/内存搬运已跳过）；
     - `level0` 问 `compute` + `memcpy` + `cpu` + `comm` + `pp_comm`；
     - `level1` 问 `compute` + `memcpy` + `cpu` + `comm`（level1 不做 pp_comm 检测，**不要问**）。
2. **是否删除已有数据**（op_metric 等中间文件）：
   - 用户选"删除" → 加 `clean=yes`
   - 用户选"保留" → 加 `clean=no`
   - **cluster db 单文件无需询问**：无 `op_metric` 解析步骤，不询问 `clean`；输出文件（`straggler_detection_result.json` / `detection_report.log`）每次直接覆盖写。通信指标缓存 `detection_output/comm_metric.json` 按源 db 指纹自动复用/重建，不参与 `clean` 询问。
3. **是否关闭慢通信带宽的跨 rank 对齐**（`no-align`，默认**否**）——**按数据级别决定**：
   - **`levelnone` / `level0`（旧带宽口径）→ 需要问**：
     - 用户选"关闭"（用全体 rank 算子时长的扁平池算带宽，适用于跨 rank 对齐失败的数据）→ 加 `no-align`
     - 用户选"不关闭"（默认，跨 rank 对齐后取组内最短时长）→ 不加
   - **`level1` / `cluster`（新两级带宽口径）→ 无需问**（`no-align` 对它们无意义，直接跳过、不展示此项）。

### 必须在最终回答中原样给出逐类别汇总表

检测结束后，stdout 会先打印一张 ASCII 汇总表（`类别 | 异常点位 | 劣化指数 | 劣化阈值`，一行一个
异常点位，避免异常多时单行过宽）。**最终回答里必须先原样给出这张表**，再给结论文本；表格没异常时按程序输出写
"无异常"，不要自己省略。

### 必须在最终回答中原样列出产物绝对路径

检测结束后，程序会在 stdout 打印 2 行产物路径（**检测结果 / 检测报告**），且**已经是绝对路径**。

**最终回答里必须原样带上这 2 行绝对路径**，禁止：
- 只写文件名（如 `straggler_detection_result.json`）或省略目录；
- 省略其中几个、或用"产物：…等"概括。

**原因**：产物目录随数据级别变化——`levelnone`/`level0`/`level1` 落在数据目录（多 job 场景为 job 输出目录），`cluster` 单文件落在 `<db 所在目录>/detection_output/`。**只有绝对路径才能让用户直接找到文件**；用户读的是最终回答，不是 stdout。

### 清理范围

若用户选删除，会清理：`op_metric/`、`straggler_analysis_output/`、`straggler_detection_result.json`、`straggler_detection_result/`、`detection_report.log`（早期版本留下的 `straggler_detection_result_flat.json` 也会一并清掉），然后从 `.db` 重新解析。**只删本 skill 自己的产物**，不动其他目录。

## 输入数据

`path` 可以是一个含多层子目录的父目录（`os.walk` 递归查找 `ascend_pytorch_profiler_*.db`），典型的：
```
<path>/
├── ascend_pytorch_profiler_0.db
├── ascend_pytorch_profiler_1.db
├── analysis.db            # 可选：含 CommAnalyzerBandwidth 带宽 → level1
└── ...
```
或常见 dump 结构：
```
<path>/
├── master_xxx_ascend_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db
├── master_yyy_ascend_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_1.db
└── ...
```

### verl colocate（训练 / rollout 混合采集，自动分离检测）

verl 混合部署时，一次采集会在同一节点产出**多组 worker*_ascend_pt 目录**（每组各自独立进程、一个 rank 一个 db）。此时训练（FSDP）与 rollout（vLLM/SGLang）的 rank 编号会重复（如都含 0~3），**绝不能混在一起检测**。

- 传入含同层 `worker*_ascend_pt` 的根目录，检测前会自动用 `scripts/classify_role.py` 分层判据（L1 backward 决定性 > L3 行为指纹 > L2 引擎词表）把 worker 分成训练 / rollout 两个"世界"，并做时间窗交叉验证。
- 每个世界**独立解析 + 独立检测**，结果分开输出：
  ```
  <path>/detection_output/training/    # 训练（FSDP）4 rank 完整检测
  <path>/detection_output/rollout/     # rollout（推理引擎）4 rank 完整检测
  ```
- 两世界各含自己的 `op_metric/`，避免 `global_rank_0.csv` 互相覆盖。
- 非 colocate 的普通数据目录不受影响，走原检测流程。

## 重要注意事项

- **只读原始数据**：解析阶段以 SQLite 只读模式（`mode=ro`）打开 `ascend_pytorch_profiler_*.db`，**不切换 journal_mode、不建索引、不写任何内容**；`DELETE` 模式的只读文件/只读挂载可正常解析，`WAL` 模式则仍受 `-shm` 可写性限制（SQLite 自身约束）。
- **缓存不完整会自动重建**：`clean=no` 时先检查 `op_metric`（每个 rank 的 CSV / 拓扑 JSON、level1 的 `analysis.db` 与通信指标缓存）；缺任意一块就提示「检测缓存不完整」并按 `clean=yes` 全量重新解析。只有源 db 也不可用时，才输出「未评估」并以非零码退出。
- **level1 降级提示**：若存在历史通信指标缓存（疑似 level1）但 `analysis.db` 缺失、已按 level0 检测，会输出一行提示，避免被误认为数据本来就是 level0。
- **回归测试**（仓库内）：`tests/skills/straggler-detector/scripts/` 下三个文件——`test_readonly_db.py`（3 例）、`test_data_availability.py`（23 例）、`test_comm_cache.py`（6 例），已纳入 `scripts/run_ut.sh`。
- **禁止创建 `_db` / 软链接中转目录**：不要为了分类或去重创建任何中转目录；直接以原始数据目录作为输入。
- **输入与输出目录分离**：纯结果目录只放检测产物，绝不混入 db 原始数据。
- **空 / master db 处理**：部分 `master_*` 目录下有空的 master db（无 `STEP_TIME`/`PYTORCH_API`/`TASK` 表），应跳过，仅用含核心表的 rank db。
- **无通信域名时（情况 A，group_name 全空）的检测退化**：按 `HOST_INFO.hostUid` 物理节点分组（相同 hostUid 的 rank 为一组）作为检测组，检测计算/IO/通信单卡类指标；通信域组间指标（`comm`，`HasNamedDomain=False` 时）**直接跳过**（无域名无法解释对应 tp/ep）。Host 维持节点间拉齐。
- **有命名域但未命中检测优先级（情况 B）**：检测组同样退化到物理节点分组，但通信域组间指标**仍然检测**（`HasNamedDomain=True`），检出慢通信组时可带域名。

## 检测原理与取舍

本 skill 是一个朴素、透明、可复现的数值检测层，不是根因分析器：

- 计算类：检测对应算子的平均执行时间；
- 通信类：两级带宽口径（组内逐卡 / 组间逐组，期望耗时 / 实际耗时），有链路矩阵时走链路级检测（桶内 median/MAD 的 z 值）；
- Host 侧：检测算子在 Host 上的耗时 / NPU 空闲时间；
- 内存搬运：检测 MEMCPY_ASYNC 平均耗时；
- 统一输入 KMeans + Z-score + 肘部法的异常检测，输出劣化数值。

它只回答四件事：检测了什么、怎么检的、劣化多少、哪些没检/为什么没检。不做根因推断，不给优化建议；需要根因/建议时，交给专用 skill。

已知不足（输出里会明确标注）：MEMCPY_ASYNC 的结构性误报、cluster 的 computing/free 仅作粗筛、PP/comm 的漏报/误报。

## 输出

> 过程日志（INFO/WARNING）默认不打印到终端，只把 ERROR 输出到 stderr；排查问题时设环境变量 `SLOWNODE_DEBUG=1` 可打开完整日志。

1. `op_metric/global_rank_*.csv` — 解析后的性能指标
2. `op_metric/group_info_*.json` — 并行域信息
3. `op_metric/` 下另有通信指标缓存：level1 为 `op_metric/comm_metric.json`，cluster 为 `detection_output/comm_metric.json`。两级带宽口径缓存 `card`（组内逐卡）/ `group`（组间逐组）；链路级口径缓存 `mode=link` 的链路指标（`links` 等）。按源 db 的 `mtime/size`、rank 集合、拓扑、算法版本与 `comm` 阈值（链路 `z_scale`）自动失效；缓存不完整时自动按 `clean=yes` 全量重建。
4. `straggler_detection_result.json` — 检测结果（schema_version 2.0，按 `faults.compute/comm/host/memcpy` 分组；链路级结果在 `faults.comm.metrics.links`）
   - 只用 `note` 承载说明文字，没有 `display_name`；
   - 数值键统一叫 `degradation`（`pp_comm` 的是等待占会话的比例，其 `note` 会说明）；
   - **该等级不参与检测的键直接不出现**：`cluster` 无 `KERNEL_AICORE`/`KERNEL_AIVEC`/`pp_comm`/`ZP_Host`/整个 `memcpy`；`levelnone` 无 `KERNEL_AICORE`/`KERNEL_AIVEC`/整个 `memcpy`；`level1` 无 `pp_comm`；
   - `thresholds` 键名：`compute` / `cpu` / `memcpy` / `comm` / `comm_link`（`adaptive_z(n)*comm`），有 PP 检测的等级另有 `pp_comm`（百分数）。
   - `evaluation.unavailable`：本次因数据缺失等原因未能评估的类别 -> 原因（schema 2.0 增量字段）；结论层回读该字段区分「无数据」与「无异常」。
   - `evaluation.partial_ranks`：仅部分 rank 缺数据时出现，记录缺失的 rank 列表（与 stdout 的「注意：N/M 张卡缺少指标数据」一致）。
5. `detection_report.log` — 可视化详情报告
6. **最终输出逐类别汇总表**（渲染到调用方 agent 的 stdout，不进任何 log 文件）——检测结束时在 stdout 打印一张 ASCII 框线表格，**一行一个异常点位**，列：`类别 | 异常点位 | 劣化指数 | 劣化阈值`（类别用 op_metric 指标列名，如 `KERNEL_AIVEC`/`MEMCPY_ASYNC`/`comm_link`；异常点位为 `ep[5]`、`tp[0,1]`、`pp[0,2,4,6]`、`worker1`、`rank 3` 等；劣化指数为数值，PP 等待占比为百分数）；无异常时打印含"无异常"提示的单行表。

## 算法说明

检测核心为 `scripts/kmeans_detector.py` 的 `general_anomaly_detection`（KMeans + Z-score + 肘部法 + 异常簇细分）。阈值分组：计算类（KERNEL_AICORE / kernel_aivec / computing_load）= `compute`（默认 1.3）；内存搬运（memcpy_async）= `memcpy`（默认 2.5）；CPU/Host（cpu）= `cpu`（默认 2.5）；通信类（comm / pp_comm 的基准）= `comm`（默认 1.3），链路级 `comm_link` 的判定阈值为 `自适应 z(n) × comm`。`io` 为旧参数名，未单独给 `memcpy` / `cpu` 时作为两者默认值。

**需要解释「为什么这么判」时，按需加载 `references/detection.md`**：指标总览（含链路级 `comm_link`）、通用异常算法逐步流程、检测组优先级、`comm` 各口径的完整公式、`cpu` 节点拉齐机制、`pp_comm` 的 `PP_WaitGap` 定义与比较域、实现文件一览。
