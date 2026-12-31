# 单服务混合长度 KV 缓存

适用目标为本仓库固定的 vLLM 和 vLLM-Ascend v0.30.0、Qwen3.8-27B、BF16、GDN、128-token 内核块。当前实现通过 CPU 合约测试，尚未完成 Ascend 真机验收。

## 启动

在 `oscar-0.30.0-explore` 分支按[安装说明](OSCAR_SERVE_GUIDE.md)安装插件，使用 [README 命令](../README.md)启动。保持一份模型、一个调度器、一套 KV 页池。每个 TP rank 管理自己对应的物理切片。

使用默认的 `candidate` 时，只加 `--enable-oscar` 即按 16K（16384 tokens）分流。已有 `--oscar-config` 时，把 `mixed_length_threshold` 合入同一个 JSON 对象或配置文件。省略字段使用默认值，显式传 JSON `null` 关闭混合分流。修改门限需要重启服务。

| 服务配置 | 首次输入 < 16384 | 首次输入 ≥ 16384 |
| --- | --- | --- |
| 省略 `--enable-oscar` | 原生 BF16 | 原生 BF16 |
| `--enable-oscar` | 原生 BF16 | OSCAR INT2 |
| `--enable-oscar --oscar-config '{"mixed_length_threshold":null}'` | OSCAR INT2 | OSCAR INT2 |

自定义门限使用正整数。若要沿用原来的 32K 门限，在启动命令中加入以下参数。

```bash
--enable-oscar --oscar-config '{"mixed_length_threshold":32768}'
```

默认混合模式在 TP0 输出 `MIXED_CONFIG mixed_length=True threshold=16384 mode=mixed`。全 OSCAR 模式输出 `MIXED_CONFIG mixed_length=False threshold=None mode=all_oscar`。JSON 中的 `null` 不加引号。旧脚本中的 `"mixed_length":false` 仍会强制全 OSCAR，启用分流时请移除此字段。

绕过 CLI 直接提供 `OSCAR_TARGET_CONFIG` 时，显式设置正整数门限可启用混合模式，显式 `null` 关闭分流。为兼容旧部署，两个字段均缺失的原始目标文件保持全 OSCAR。混合模式下原生请求与长请求共用服务初始化流程，需要完整的 OSCAR 算子和旋转权重。

按引擎首次收到的完整 prompt token 数判定，包含模板和多模态占位。分块预填充、命中前缀、MTP 草稿、抢占重入、输出跨界以及同一流式会话续写均保持首次格式。缺少最终长度的流式输入按首次提交的长度决定。当前没有在线迁移活跃请求的 KV。

## 物理页和调度

- [调度与映射](../oscar_ascend/integration/mixed_length.py)沿用同一个 BlockPool、请求页表、自由链表、引用计数、回收和写时复制队列。无卸载、已登记请求数不超过最大并发且全部固定为 BF16 时，单线程调度器在 `schedule`、`update_from_output` 入口各切换一次原生 FULL 规格，退出时恢复。两个入口分别判断当前请求，防止两次调用之间混入长请求。混排、超长等待队列和启用卸载时按请求选择规格。升级 vLLM 时需复查这些调用点和线程模型。
- TP4 开启 APC 时，原生页在两个 384 KiB 区域分别存放 K、V，容量为 768 tokens。OSCAR 页在相同位置存放 INT2 数据和精确窗口，容量为 2304 tokens。模型和 KV backing 均只分配一次。每个物理 ID 在同一时间只属于一个组。
- TP8 复制 KV 头时，快照区放大到可容纳同一页的 K、V。默认窗口和 MTP3 下物理页由 545312 增到 605184 字节。原生每页 384 tokens，OSCAR 开启 APC 后每页 1152 tokens。此配置必须单独核算可用页数。
- 调度器和卸载组件使用物理 ID。worker 按行转换为 128-token 的内核块，跟随原生行交换与压缩。TP4 每个 BF16 页展开 6 块，每个 OSCAR 页展开 18 块。TP8 原生每页使用 3 块，跨过同页的另一半。
- 哈希从第一个块就区分格式，保留原有租户盐。相同内容跨格式不共享 FULL 或 GDN 状态。独立 APC 按各自的完整页边界命中。连接卸载时保留统一调度边界，TP4 为 2304 tokens。短前缀外部命中率可能下降。
- `OscarAscendStoreConnector` 复用原有 DDR/SSD transport 和 GDN 处理。原生 FULL 按物理页传两段 BF16，每个对象最多 16 层。OSCAR 继续使用 packed_v2。交换、恢复、TP 完整性检查及私有对象删除均保留格式。保持原有 `kv_both`、`kv_load_failure_policy=fail` 约束。

外存前缀发布时要求所有 TP rank 的完整数据就绪。回迁时先核对完整清单和前缀身份，再检查实际要读的对象。例如 TP4 本地已命中 2304 tokens，外存检查点为 4608 tokens，只需补齐后 2304 tokens 对应的 3 个 BF16 页或 1 个 INT2 页、INT2 路径的末端精确窗口，以及两条路径都需要的 4608 位置 GDN 状态。本地页的外存副本被淘汰不影响此次命中。任何 rank 缺少必要对象时，查找会继续尝试更短的检查点。已选中后才发生的必要对象丢失仍按 `kv_load_failure_policy=fail` 处理。

### TP4 的 GDN 页容量与卸载

对 17 层 FULL、48 层 GDN、TP4、PP1、MTP3、APC align 的目标物理页布局，插件自动将设备上的 GDN 从 3 组各 16 层合并为 2 组各 24 层。全 OSCAR 和 mixed 均适用，支持本仓库的 `OscarAscendStoreConnector`。启动时可在 `PREFIX_CHECKPOINT_FIX` 行确认 `gdn_groups=2x24` 和实际 `pool_blocks`。关闭 OSCAR 时使用上游原生分配器。TP8、关闭 APC 等其他几何不触发重排。

| 启用 OSCAR 的服务 | BF16 可恢复边界 | INT2 可恢复边界 | 活跃请求末端检查点保护 |
| --- | --- | --- | --- |
| mixed，无卸载 | 768 | 2304 | `pressure_aware`，分配受阻时可归还空闲引用 |
| 全 OSCAR，无卸载 | 无 BF16 路由 | 2304 | `active_prompt_checkpoint_v1`，保持到请求释放 |
| mixed，开启卸载 | 2304 | 2304 | `active_prompt_checkpoint_v1`，遵循原生延迟释放 |
| 全 OSCAR，开启卸载 | 无 BF16 路由 | 2304 | `active_prompt_checkpoint_v1`，遵循原生延迟释放 |

卸载时，`KV_OFFLOAD_READY` 显示 `groups=3`，其中包含一个 FULL 组。`KV_OFFLOAD_GEOMETRY` 的三个 `layer_count` 依次为 17、24、24。调度器和全部 TP worker 在启动时核对层名与本地组号，需一起重启。远端 `packed_v2` 按固定层名顺序存取，48 个 GDN 状态仍分成 3 个对象，每个对象 16 层，加载时分 32 段。相同模型、格式与缓存身份下无需因这次重排清空外存。每个端点的 GDN 传输量仍为每卡 19.40625 MiB。

在目标配置下，启动日志给出 `KV_LAYOUT layout=mixed_gdn` 和 `page_bytes=786432`。每层每个 ID 使用 768 KiB。17 层共用一个 backing，物理上有 34 段，每段连续存放所有 ID 的 384 KiB 行。一个 ID 对应这 34 段里的同一行号，合计 12.75 MiB。

| ID 归属 | 同一行号上的数据 |
| --- | --- |
| 原生 FULL | 每层各用两段存放 768 个 token 的 BF16 K 和 V |
| OSCAR FULL | 每层第一段前 324 KiB 存 2304 个 INT2 token，第二段前 333336 字节存 323 行精确 K/V 和标签 |
| 任一 GDN 组 | 第 0–23 段各放一层 384 KiB SSM，第 24、25 段各放 12 层 30 KiB 卷积历史。其余空间在该 ID 归属 GDN 时空闲 |

两组 GDN 使用不同 ID。单个状态内部连续，MTP 按 384 KiB 的页间步长读取。物理页复制和清零覆盖全部 34 段。对比 perf 的每层 828 KiB，省下了原先每层单独预留的两段卷积历史。同等 KV 预算下可用 ID 的理论增幅约为 `828 / 768 - 1 = 7.8%`。实际容量受图和工作区开销影响。全 OSCAR 继续使用[每层 650 KiB 的布局](OSCAR_030_EXPLORE.md)，以 `layout=compact_gdn` 和 `page_bytes=665600` 为准。

以每卡 10.03 GiB、平均输入 9661.5、输出 512、并发 32 为例。新混合池约有 805 个物理 ID，其中一个是空块。短请求生成后期约需 `ceil(10174 / 768) = 14` 个 FULL 页，加上 `2 × (1 + 3) = 8` 个当前与投机状态页。32 条约需 704 页，另需覆盖换页时的临时占用。启动日志的 `NPU KV cache size` 依据 INT2 和最大上下文折算，不能直接除以短请求长度来推算并发。

前缀命中率为零时，活跃请求仍可保留最后一个可复用的 GDN 检查点。只有无卸载的 mixed 在分配受阻时按需归还独占的额外检查点引用，保留正在使用、共享或即将命中的状态。释放引用后原生缓存仍可命中，直到 LRU 淘汰对应物理页。显存紧张时可能降低后续前缀命中率。持续保护的路径应额外预算每条请求最多 2 个独立的检查点 ID，直到请求释放。验收时同时比较压测中段的 Running、Waiting、Preemptions、KV 使用率和客户端 TTFT。单看 KV 使用率接近 100% 不能判定排队。

可用 `python -m pytest -q -s tests/test_mixed_gdn_capacity.py` 复现相同显存预算下的 CPU 调度对照。测试使用合成输入长度和 MTP 接受数，等待步数不能直接换算为真机时间。`tests/test_offload_compact_gdn.py` 通过 CPU 张量及内存存储模拟器验证不同容量和不同页号间的恢复、MTP 状态选择和恢复，未覆盖真实 NPU 与存储链路。

## 计算、图与 MTP

[Attention 分发](../oscar_ascend/integration/mixed_attention.py)在 FULL 层内部进行。纯短批调用 AscendAttentionBackendImpl，纯长批调用原有 OSCAR 算子。混合 eager 批次按完整请求拆分，连续部分使用切片，离散部分收集后写回原顺序。GDN、残差和采样顺序保持不变。

目标配置是主模型 `FULL_DECODE_ONLY`、MTP3 草稿 `enforce_eager=true`、单副本 TP4。草稿沿用主请求格式和虚拟块表。异步采样时含原生行的批次启用 Ascend 已有的长度修正，OSCAR 保留拒绝采样和槽位校验逻辑。实验性 request-window 存储与这个实现不兼容。

使用 Ascend 0.30 默认的 ACLGraphWrapper。手动启用的 BreakableACLGraphWrapper 只按尺寸索引图，可能拿错路由，因此 mixed 在这种 FULL 捕获前会明确报错。每个图尺寸区分原生、OSCAR 和混合三类，多请求图才需要混合路径。路由比例和顺序变化复用同一混合图。Eager 和 MTP 缓存按设备、流、路由和 CPU 查询边界复用索引，连续行直接切片。每轮更新有效槽位、长度和物理页表，避免引用上轮的接受位置。

### 短请求的后两轮 MTP

默认 `candidate` 在普通 TP、DP1、PP1、PCP1、DCP1 的单 FULL 层稠密 Qwen3.5 MTP 上尝试裁剪。主模型和第一轮 MTP 需要完整的 token 序列。第二、三轮每个请求只需要一行，Ascend 0.30 的 eager 草稿仍可能按首轮行数执行。以并发 32、每请求验证 4 个 token 为例，后两轮各从 128 行缩到 32 行，三轮草稿模型共从 384 行缩到 192 行。输入行数不能直接换算成吞吐收益。

- 纯短和混排都在草稿模型入口裁剪输入、位置、隐藏状态和可选的嵌入。保留原始请求顺序及丢弃槽位，调用结束恢复上下文。只有实际形状、模型和并行方式都通过检查才裁剪。草稿图、首轮、捕获、并行草稿和不支持的通信组合沿用原路径。
- 同一步内复用 worker 已排好序的请求路由。换行后重新取路由，更新请求列表后丢弃上一步结果。纯短时跳过 OSCAR 写槽所需的设备端位置计算。原生 BNSD 和默认 KV 视图在初始化时绑定到同一个物理池。
- 异步拒绝采样仍需校正原生 FIA 读取的长度。满足条件时先构造后两轮的独立 CPU 长度副本，首次执行后续 BF16 Attention 前再等接受数，两个草稿轮次共用这一批接受数。混排同时更新原生子批，INT2 继续使用已校正的设备长度。缺少完整异步计数时沿用即时校正。
- GDN 分组、前缀边界、保留策略以及卸载对象格式与 `f7b5d13` 相同。原生检查点策略在初始化时构建，常规 decode 无需重复创建。

### 统一解码算子

主模型混合 FULL 图在 V4、D256、GQA 比例不超过 8、每请求查询长度不超过 4 时使用统一读取。其它几何仍走原有双后端混合图。纯短批、纯长批、混合预填充和 MTP 草稿沿用各自的原始 Attention 后端。

1. 固定地址的掩码区分两类行。两套 KV 写入槽位互斥，填充保持负槽位。BF16 行先由原生 reshape_and_cache 写入。INT2 行在读取完旧窗口后写入。
2. `prepare_mixed_attention_tasks_out` 按请求边界分配任务。BF16 行使用类型 3，覆盖从第一个 token 到当前查询的因果范围。INT2 行保留 V4 的压缩历史、精确窗口和当前块三种来源。
3. `attention_cv_mixed_decode_out` 在同一轮 Cube/Vector 调度中直接读取两种格式。BF16 读取未旋转的 Q 和本行原生页，沿用 128-token 虚拟块映射。INT2 保持原旋转域。两类任务共用 FP32 累积和 LSE 合并缓冲区，无需为非参与行复制整张空页表。
4. `copy_validate_mixed_out` 在最终校验写回时为 BF16 行取合并值，为 OSCAR 行取逆旋转结果。旋转矩阵乘法仍按静态形状运行。混合图中 BF16 行的分块及归约顺序与原生 FIA 有区别，需检查生成结果、MTP 接受率和业务精度。

源代码由 `python tools/generate_mixed_decode.py` 从 V4 生成，`--check` 检查一致性。设备测试覆盖 q1、q4、跨页、重复图回放和交换路由，分别与 FP32 参考和原 V4 算子对比。当前主机仅完成 CPU 验证。

## 服务日志

已在 `f7b5d13` 上做过可编辑安装的服务，拉取本轮 Python 更新后重启所有 worker 即可。从较早版本或非可编辑安装升级时，在原昇腾环境执行 `python -m pip install --no-build-isolation --no-deps -e .` 并重启。可直接检查 `vllm serve` 日志。

```bash
grep -E 'MIXED_CONFIG|KV_LAYOUT|MIXED_ROUTES|MTP_COMPACT|MIXED_LATENCY|Running:|Mean acceptance length|[Pp]reempt|ERROR' server.log
```

| 记录 | 含义 |
| --- | --- |
| `MIXED_CONFIG` | TP0 加载的插件路径、配置文件、阈值和运行模式。`mode=all_oscar` 表示所有请求都使用 OSCAR。 |
| `MIXED_ROUTES` | 调度器每次汇总时打印累计注册数。来自请求上固定的路由标记，含未完成请求。对应统计 JSONL 的 `REQUEST_REGISTERED.mixed_route`。 |
| `MIXED_LATENCY` | 按请求固定路由分别汇总成功结束的非流式输入请求。TTFT 从调度器登记算到首次输出，TPOT 为首末输出间隔除以输出 token 数减一，再按请求平均。只有一个输出 token 时不计 TPOT。 |
| `MTP_COMPACT` | TP0 首次完成裁剪时记录 `result=applied`，输入形状或模型检查不通过时记录 `result=kept_padded` 及原因。按路由和结果各打印一次。 |

例如 `MTP_COMPACT route=native result=applied draft_index=1 input_rows=128 live_rows=32` 表示一个纯短批次在第二轮实际按 32 行完成了草稿模型前向。行数随负载变化。没出现这条日志时，先查看是否有需要裁剪的后续 eager 草稿和 `kept_padded`，仅凭 `MIXED_ROUTES` 无法确认裁剪。`route=mixed` 的成功日志可以确认至少有一次长短混排的后续草稿完成裁剪。

正常请求不打印逐请求、批次、预填充、图捕获或回放明细。`MTP_DISCARD_BRIDGE` 仅由 TP0 在首次处理 OSCAR 后续草稿丢弃掩码时打印。`requests` 表示整批请求数，可能包含原生行。

生产路径已移除逐请求写入采样、回读和后台线程。不会输出旧版 `MIXED_KV` 采样告警。图输入地址、同一请求路由不变性和设备端错误状态仍会校验。

### 排查混合预填充

长请求的首次预填充与续块要分开看。拆分后按 OSCAR 子批的 CPU 长度上界和查询边界重新计算无历史后缀，同时保留设备端检查。续块及已有前缀仍需读取历史。对满足条件的批次，短解码查询可以单独执行。复用准备结果仅限同一前向上下文、同一流和同一个 OSCAR 子批对象。

`decode batches=0` 表示统计窗口内没有纯解码批次，同批仍可包含解码请求。对比纯短请求和混合负载下原生路径的 `MIXED_LATENCY`，观察长预填充对短请求的影响。聚合生成吞吐本身不能量化某个算子的耗时。

## 真机验收

CPU 上执行 `python -m pytest -q -s tests/test_fast_mixed_scheduler.py -k 10k` 可复现规格切换对照。对照组仅去掉两个外层作用域，沿用相同的页池、分流、逐请求切换和随机种子。测试逐步比较运行队列顺序、每条请求实际调度的 token 数，并输出进入 BF16 规格的次数。

建议先关卸载，固定 DP1、TP4、并发 32、输出 512、MTP3、相同输入顺序和请求速率。在独立服务上分别跑原生、`f7b5d13` mixed 和当前 mixed。用不含测试前缀的请求预热，把启动和图捕获排除在计时外。每轮从相同缓存状态开始，避免上一轮请求人为抬高命中。建议每组至少测三次，取中位数并保留每轮结果。

| 数据 | 关注项 |
| --- | --- |
| `10k_100` | 排除预热请求后按计数增量确认 100 条原生、0 条 INT2。看并发能否跑满 32，再对比客户端的 duration、TTFT、TPOT、吞吐与原生的差距，记录服务端 MTP 接受长度。 |
| `biz-32k-80` | 同时对照全 OSCAR，按相同顺序提交 230 条，核对实际路由、前缀命中率和总耗时。 |
| `mixed_length_gsm8k` 两轮 | 65 条再重复一次，第二轮保留第一轮的缓存，核对两类请求的完成数、延迟和命中。 |

先在已编译的目标环境运行真实设备对照测试。下面沿用仓库既有的测试环境变量和 configs/target.json 中的卡号，服务启动无需这些变量。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 OSCAR_RUN_NPU_TESTS=1 python -m pytest -q tests/test_mixed_perf.py
```

在同一组卡上依次启动上表三种服务。使用相同权重、TP、生成参数、图尺寸、最大长度和模型别名。用 `MIXED_ROUTES` 核对分流计数，确认服务没有设备端校验错误。可加 `--enable-prompt-tokens-details` 查看缓存 token 数。服务 URL 默认是 `http://127.0.0.1:1144`，模型别名默认是 `qwen3.8`。

依次在对应服务运行时执行下列采集命令，最后执行 compare。

```bash
python tools/verify_mixed_length.py run native native.json
python tools/verify_mixed_length.py run oscar oscar.json
python tools/verify_mixed_length.py run mixed mixed.json
python tools/verify_mixed_length.py compare native.json oscar.json mixed.json
```

自定义门限时，三条 `run` 命令都要追加相同的门限参数，例如 `--threshold 32768`。脚本需要门限至少为 2 才能构造非空短请求。`compare` 从报告读取门限。

脚本使用相同的嵌套 token ID 输入，默认覆盖 1024、16383、16384、16385，依次运行纯短、纯长、并发混排及重复请求。校验服务返回的实际输入长度，短请求按原生、长请求按全 OSCAR 逐 token 比对。输出不一致时报告首个差异位置并非零退出。报告中的 0、1 分别代表首次和重复运行。并发提交和分流汇总均无法证明长短请求命中同一执行批次。TTFT、TPOT 和生成吞吐是客户端观测值，包含传输开销与 MTP 成组返回影响。

还需开展以下独立检查。

1. 对照 eager 和图模式，反复交换长短请求比例及顺序，覆盖 q1、q4、MTP 拒绝、连续抢占、取消、重复前缀和跨界生成。检查无非法槽位、异步读旧页及异常 NaN。
2. 开启 README 的 connector。在可控内存压力下分别触发原生及 OSCAR 页的外存命中和私有交换。用卸载日志确认实际传输、恢复和清理，检查各 TP rank 的输出一致性。只重复请求可能一直命中 HBM。
3. 对同一负载记录预热后的吞吐、P50/P99 延迟、峰值 HBM、图捕获增量、实际可分配页数及 MTP 接受率。另以业务语料或长上下文任务评估准确率。边界脚本用于回归，不能代替业务精度或性能验收。
