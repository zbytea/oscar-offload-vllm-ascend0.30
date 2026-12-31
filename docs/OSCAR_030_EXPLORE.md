# 纯 OSCAR 0.30.0 探索分支

分支 `oscar-0.30.0-explore` 从 `origin/main` 的 `dff70c1` 开始，目标是 Qwen3.8-27B、TP4、PP1、BF16、MTP3、前缀缓存和可选 MemCache。本文介绍全 OSCAR 路径。复现时请在 `--oscar-config` 中显式设置 `"mixed_length_threshold":null`。当前默认配方开启[混合路由](MIXED_LENGTH.md)，使用另一种页布局。关闭 OSCAR 仍使用原生服务。文末给出真机对照方法。下面的容量数字来自物理布局和 vLLM 0.30 规划器，吞吐、时延和任务精度仍待昇腾实测。

## 为什么先改存储

[OSCAR 论文](https://arxiv.org/abs/2605.17757)使用离线、感知注意力的旋转和裁剪。这里保留既有权重、按头均值、裁剪参数、INT2 编码、FP32 量化元数据、当前块 BF16 和 FP32 合并。在 [OSCAR 的 SGLang 实现](https://github.com/FutureMLS-Lab/OSCAR/blob/218d3ff3036ea4cae54da66e388e2737c072503d/python/sglang/srt/mem_cache/mixed_kv_prefix_mixin.py#L102-L148) 中，前缀可共享范围和精确窗口需要一起管理。本分支沿用 vLLM 的物理页快照，避免要求每次切换终点都去重算窗口。[vLLM TurboQuant](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/turboquant/config.py) 对 K、V 分别核算 packed 字节和对齐。这里同样从有效字节倒推存储步长，保留 OSCAR 的数值算法。没有引入 TurboQuant 码本、跳过首尾层量化或另开 BF16 池。

本地 TP4 每层每卡 1 个 KV 头，D=256。以下都以单卡为单位，1 KiB = 1024 B。

| 项目 | 计算 | 大小 |
|---|---|---:|
| 每 token 每 FULL 层 | K 和 V 各 256 个 INT2 加 4 个 FP32 参数 | 144 B |
| 一页 packed | 2304 × 144 | 324 KiB |
| 一份窗口 | (64 sink + 256 recent + 3 回滚) × (1024 B BF16 KV + 8 B tag) | 333336 B |
| 窗口步长预算 | 向上对齐到 2 KiB | 326 KiB |
| 单层 GDN | conv [6, 2560] 与 SSM [12, 128, 128] 均为 BF16 | 30 + 384 = 414 KiB |

main 按 conv、SSM、padding 保留 30 + 384 + 384 KiB。FULL 使用一个 ID 时，conv 的 30 KiB 空着，packed 留下 60 KiB，窗口还剩约 58.48 KiB。GDN 使用一个 ID 时，每个 798 KiB 的位置只放一个 414 KiB 状态。旧 perf 的 828 KiB 方案让两个状态都能放入单层预算，但只需要 24 个位置，17 × 2 个槽位仍有 10 个空位。

### 新布局的地址

4 个 FULL 层共享一段内存，这样每个块可以把 4 份 packed 区和 4 份窗口区分别看作完整的一行。全池有 N 个 ID。先排列所有 N 行 packed，再排列所有 N 行窗口。前 16 个 FULL 层分成 4 组，最后 1 个 FULL 层单独放置。17 层使用同一块底层分配，内存按需解释为 FULL 或 GDN。

```text
一组 4 层，观察同一个物理 ID p

                    区域 A 的第 p 行，1296 KiB
作为 FULL     [324 packed][324 packed][324 packed][324 packed]
作为 GDN      [414 state ][414 state ][414 state ][54 空闲]

                    区域 B 的第 p 行，1304 KiB
作为 FULL     [326 window][326 window][326 window][326 window]
作为 GDN      [414 state ][414 state ][414 state ][62 空闲]
```

同一个 ID 在同一时刻只能属于一个逻辑组。图中上下两种解释互斥。假设当前 ID 属于 GDN，4 组每组可放 6 份状态，合计 24 层。两个不同 ID 刚好能装下 48 层。GDN 每层的 conv 和 SSM 内部保持连续，只有跨 ID 的步长变化。MTP 状态复制按实际地址和 `stride(0)` 定位。一个 FULL ID 仍然同时覆盖 17 层的 2304 个 token。

以各组起点为零，令 A = 324 KiB，B = 326 KiB，w = 4 或 1，i 为组内 FULL 序号。

* packed 起点为 `p × w × A + i × A`。
* 窗口起点为 `N × w × A + p × w × B + i × B`，先 K 再 V，最后是 int64 位置标签。
* GDN 两组各自按组内序号 j（0 至 23）取第 `j // 6` 组内存。余数 0 至 2 用 A 区，3 至 5 用 B 区。在所选行内，偏移为 `(j % 3) × 414 KiB`。末个独立 FULL 层不存 GDN。
* 规划阶段先以 650 KiB 计算公共块数，所有 TP rank 收敛到相同预算后再将 3×16 调整为 2×24。临时预热池可能仍有 3×16，支持单 ID 预热。设备侧视图始终读取规划器给定的层顺序。
* 一次物理块复制覆盖 5 段内存的 10 个区域。卸载复用清理按 10 个整行再加 17 份 tag 清理。无卸载场景不额外启用逐页 Python 清理。无效 tag 取 int64 最小值，按 BF16 解读均为正零或负零，避免初始化时把别名状态填成 NaN。

对应 [缓存结构](../oscar_ascend/integration/compact_gdn.py)、[规格选择](../oscar_ascend/integration/specs.py)、[内存分配](../oscar_ascend/integration/cache_release.py) 和 [运行时绑定](../oscar_ascend/runtime.py)。

## 容量模型

| 单卡指标 | main 纯 OSCAR | perf 成对布局 | explore |
|---|---:|---:|---:|
| 每层每 ID | 798 KiB | 828 KiB | 650 KiB |
| 每个物理 ID | 13.25 MiB | 13.75 MiB | 10.79 MiB |
| GDN 逻辑组 | 3×16 | 2×24 | 2×24 |
| 一个 48 层 checkpoint | 39.74 MiB | 27.49 MiB | 21.58 MiB |
| 存 GDN 时的空闲字节占比 | 51.17% | 29.41% | 10.08% |
| 固定 10.03 GiB 预算下的 ID 总数 | 775 | 747 | 951 |
| 9662 token 活跃请求 | 17 ID，225.22 MiB | 13 ID，178.70 MiB | 13 ID，140.28 MiB |
| 32768 token 活跃请求 | 27 ID，357.70 MiB | 23 ID，316.16 MiB | 23 ID，248.19 MiB |

表中每 ID 为 17 层的总预算。GDN 有效字节为 48 × 414 KiB。纯容量比为 798 / 650，即相同 HBM 约多 22.8% 的物理 ID。一个完整 GDN checkpoint 份额降低约 45.7%。按 10.03 GiB 举例只为固定变量，新服务可用内存应以启动日志为准。

活跃 ID 的简化计算为 `ceil((L + 3) / 2304) + G × (1 + 3)`，L 为当前已计算长度，G 为 GDN 组数。假定没有共享前缀，MTP 已分配 3 个额外位置。每个额外独占的 checkpoint 再加 G 个 ID，同一物理块被租约和请求同时引用只算一次。空块、调度中的预留、分块、共享、排队、抢占和保留的前缀都会影响实际并发。容量扩大后，有复用距离的负载可能保留更多可命中的状态。对已满并发、无复用、没有内存压力的场景，容量增加本身不会加速计算。

## 执行和精度边界

* 仍由同一套纯 OSCAR 路径服务长短请求。现有图使用固定的地址和按层步长。未新增按长度选图逻辑。插件和 AscendC 代码发生改变，第一次启动要重新预热。
* MTP 草稿层沿用既有单位矩阵和零均值。跳过三次输入单位矩阵乘法和减零，保留工作区与查询校验。输出可直接读取已舍入的结果，地址重叠时保留隔离拷贝。目标模型各层继续使用校准旋转。仅在 BF16 有限值上做了 CPU 对照。
* 纯 OSCAR 异步 MTP 用原生接受数事件在设备流之间等待，防止下一步重排块表时上一轮还在读写 GDN。同步调度在 CPU 重排前等待原生事件。卸载沿用独立事件，覆盖额外的状态保存。
* 官方数学路径的 Q1/Q4、C4/C16 系列按同一 forward 的固定可见边界裁剪 packed 历史读取。对长度 C，读到 `min(C, max(min(sink,C), C+1-recent))` 之前，之后由精确窗口提供。保留原有切分、补零、同步和 FP32 归约顺序。每个 KV 头每次完整遍历历史最多少读 255 × 144 = 36720 B。该数值不能直接换算成核耗时。
* 本地 PC 仍以 2304 为联合边界，GDN 粒度 768。MTP 可能要求多匹配一页。保留原有 prompt checkpoint 租约。相同 token 前缀可有同一原生 hash，先前计算时的 chunk 切点、命中长度和 BF16/INT2 可见范围仍可不同。地址正确、窗口齐全和数值逐位相等是三项独立的验证目标。
* 外部 `packed_v2` 仍按层名发送 GDN 3×16。只读取本地未命中的后缀。不同物理布局由命名空间隔离，切换后按冷缓存预热。长前缀只恢复首页 sink 和末页 recent。中间页可以继续作为历史使用，后续如命中这些页作为终点，会退回更早且窗口完整的联合 checkpoint，再尝试外部命中。物理块复用和 reset 会清除标记。私有 swap 携带缺失信息，避免误认为所有窗口都完整。
* 非目标几何沿用原有布局。紧凑布局要求候选 v4、TP4/PP1、17 个 FULL、48 个 BF16 GDN、序列维在前的 conv、对齐模式、MTP3、PC、64/256 窗口。目标布局匹配后发现 rank 或描述符不一致会报错，避免错误解释共享内存。

## 昇腾验证

在安装了匹配的 vLLM 和 vLLM-Ascend 0.30.0、CANN 和 torch_npu 的环境中，重新构建并重启所有 worker。

```bash
pip install --no-build-isolation --no-deps -e .
```

沿用 [README 的启动命令](../README.md#快速启动示例)并加上 `--oscar-config '{"mixed_length_threshold":null}'`。先检查日志。

```bash
grep -E 'KV_LAYOUT|PREFIX_CHECKPOINT_FIX|KV_OFFLOAD_GEOMETRY|Available KV cache memory|KV cache size|Graph capturing finished|Running:|Prefix cache hit rate|Mean acceptance length|preempt|ERROR' server.log
```

目标行包含 `layout=compact_gdn full_layers=17 gdn_groups=2x24 page_bytes=665600 full_tokens=2304`。核对实际 `pool_blocks`。启用卸载后核对 17/24/24 分组和三组物理 ID。用 [冷、热与分块配对工具](VERIFY_OSCAR_PATHS.md) 在相同模型、相同校准产物下分别对照 BF16、main 和 explore，检查首个分叉、共同候选 logprob 差异以及精确命中长度。对业务集另做答案正确率或任务打分，logprob 一致率无法替代任务评测。

吞吐测试关闭诊断 logprobs，固定 TP4、DP1、并发 32、输出 512、相同输入顺序、MTP3 和分块预算。分别运行 10k_100 无复用、32k 80% 重复 230 条、65×2 开卸载三组。记录各自的冷启动和热运行，隔离两臂的 PC 与远端命名空间。至少重复三次，比较时长中位数、TTFT/TPOT 分位、输出吞吐、本地和远端命中、抢占及接受长度。对照只用相同负载和启动配置。图捕获和首次编译时间另记。

## Attention 内核对照

本轮起点是 `578aca5`。该版本收到的反馈只覆盖服务启动。[Issue #5](https://github.com/zbytea/oscar-offload-vllm-ascend0.30/issues/5#issuecomment-8248505478) 的时间取自 `mixed-length-oscar-perf`，可用于排查共用的内核。两个分支的容量、MTP 和执行路径有差别，必须用相同负载在 explore 上重新测量性能。服务配置和缓存格式延续 `578aca5`。

| 路径 | 执行变化 | 保留的约束 |
|---|---|---|
| C16 历史 | 最后一轮满足条件时拆成 4 或 8 成员的簇。V 提前装入 L1，最后 4 个 P 的等待移动到相应 PV 之前 | 整个 16 成员簇先通过原资格检查。每个 query 内的 KV 遍历顺序、alpha 更新、原子 PV、FP32 最终合并不变 |
| C4 和 C16 当前段 | 完整 KV256 tile 允许 Cube 直接读取已旋转的连续 BF16 输入，免去写回全局工作区。C4 普通任务提前载入 V | 单 KV 头、地址对齐、范围有效才直读。尾部和多头继续走工作区。两条路径都做有限值校验 |
| C4、C16、Q1、Q4 | 已核对全部 tag 的精确窗口批量做有限值检查。历史中全部被窗口覆盖的 lane 直接发布零值 | 物理地址、tag 错误和异常数据保留原有检查。失效位置不能读 KV。仍保留 Cube 读取所需的完整填充 |
| Q1、Q4 | 单 KV 头按连续行搬运 Q，精确段按实际 16 列对齐范围发布，按活跃行清分数，预取 V | 维持分片、信号与 Softmax 顺序。历史 INT2 仍按 tile 解包，实际参与计算的 BF16 操作数仍经 GM 交给 Cube |
| MTP 和收尾 | 单位矩阵草稿的连续 Q 可以直接送进验证算子。V4 收尾的两次 guard 合为一次同流提交 | 地址重叠、非连续输入保留复制。收尾检查涵盖原五组状态，保留两个图可见写入。旧扩展或分组诊断仍可使用原 guard |

### C16 调度的代价

使用 6 个 Q 头、1 个 KV 头、单 split、至少 8192 个输入 token 且存在完整一轮的场景才会拆簇。首轮及中间完整轮次维持原有分配。末轮不足或等于四分之一的核有簇时，每簇拆成四个 4 成员的单元。超过四分之一且不超过一半时，每簇拆为两个 8 成员的单元。其他形状维持原簇宽。判定仅依赖现有启动参数。多请求和含空洞的任务仍以逐簇设备校验为准。

单请求、已有 16384 token、20 个 Cube 的静态示例中，续算 8192 token 时，24 个完整簇变成 20 个完整簇加 16 个小簇，共覆盖 384 个 query 组。历史解包 tile 数从 1984 升到 2752。续算 16384 时，48 个完整簇变成 40 个完整簇加 16 个小簇，共覆盖 768 个组，历史解包 tile 数从 3904 升到 4416。解包重复和核间负载均衡需要通过设备耗时一起评估。统计中 `cluster_stats[:, 0]` 表示实际执行的簇数，第二列表示实际成员数，不能再简单地用第一列乘以 16。

### 真机检查

拉取新代码后需要重新编译并重启进程。沿用原来的启动参数。可先在一张空闲的 910B 上运行以下独立检查，无需开启 profiler。

```bash
python -m pip install --no-build-isolation --no-deps -e .
python -m tools.check_explore_cv --plan
python -m tools.check_explore_cv
```

该命令默认使用当前可见的第 0 张 NPU。首组为 513 token 的 C4 续算，其次为 8192、16384 token 的 C16 续算，历史均为 16384。复用相同的准备结果，逐位比较 partial、LSE 和状态，核对服务内核实际执行的簇数，再报告交替执行的 5 轮 CV 事件时间。对照算子是仓内保留的 `official_perf_cluster*`，它和 `578aca5` 的服务路径存在差别，包括延迟初始化。该工具只覆盖 prefill CV。本地没有 CANN 或 NPU 时可使用 `--plan` 检查选路。

上机还需要验证 Q1、Q4、图重放与端到端请求。先用同一批短提示和长提示分别检查冷、热缓存的输出和 MTP 接受长度，再执行上文的三组业务负载。重点关注分块位置跨 8192、上下文跨 2304 页、MTP 回滚以及开启卸载的二次命中。保留 `578aca5` 单独重新编译的结果做服务级对照，排除首次编译和图捕获时间。

### 分解已有的设备时间差

拿到同一 rank 的两份原始 kernel_details.csv 或 csv.gz 后，可按真实请求数归一化，原表 60 条和 30 条的示例如下。

```bash
python -m tools.compare_cv_exports perf/kernel_details.csv base/kernel_details.csv --requests 60 30 > delta.csv
```

首个输入的第一维在 1024、16384 处分桶。每桶按核名保留后缀，按归一后的耗时增量降序排列。缺失形状单列，疑似通信按名称单列。先对账总时间和每桶调用数。对于两边都有的核，`volume_delta_s` 以基线均价计算调用数变化，`mean_cost_delta_s` 是按候选侧调用次数计算的均价变化。新增或消失的核只报告总差值。小 M 包含多种形状和辅助操作，不能单独作为 decode 阶段证据。原始表缺失时，无法把 Issue #5 中小 M 桶的约 55.49 秒未解释差额归给具体算子。
