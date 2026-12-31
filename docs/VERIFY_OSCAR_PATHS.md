# 在相同输入上对比纯 OSCAR 冷缓存、热缓存和分块预填充

`tools/verify_oscar_paths.py` 通过 vLLM 0.30 的 `/v1/completions` 接口逐条发送预分词输入。它记录实际命中的 token 数、客户端首 token 延迟、生成 token ID 和每一步的候选 logprobs。脚本只用 Python 标准库，可在单独的客户端运行。

## 1. 验证冷、热请求

在 explore 上复现纯 OSCAR 时，用 `--enable-oscar` 并在 `--oscar-config` 内设置 `"mixed_length_threshold":null`。否则短供体可能分配到 BF16 路由，无法给较长的 INT2 请求提供前缀。保留 `--enable-prefix-caching` 并增加 vLLM 自带的 `--enable-prompt-tokens-details`。先用 DP1、无卸载、无其他流量的实例，固定权重、旋转矩阵、MTP 和解码参数。下例假设服务实际使用 `--max-num-batched-tokens 16384`，把 `MODEL` 换成服务的模型名。需要鉴权时由环境变量 `OSCAR_PROBE_API_KEY` 提供密钥。

```sh
python tools/verify_oscar_paths.py record \
  --model "$MODEL" --base-url http://127.0.0.1:8000/v1 \
  --length 20736 --hits 4608 9216 16128 --donor-lookahead 2304 --max-tokens 32 \
  --repeats 3 --warmup --prefill-budget 16384 --output oscar-16k.json
```

* 默认生成固定随机种子的 token ID 序列，ID 范围为 100 至 9999。合成数据用于检查执行路径。用 `--token-ids inputs.json` 替换 `--length` 即可测试真实业务输入。文件是一个整数数组或多个整数数组组成的 JSON 数组，包含需要的模板和特殊 token。所有序列长度都必须大于最大命中目标加上供体额外共享长度。
* 每轮自动包含零命中的冷请求。每次试验使用独立的 `cache_salt`，不清空服务缓存。对于目标命中 H，原生 MTP 如需丢弃最后一页，先发送相同的前 H + 2304 个 token 加一个不同的 token，输出 1 个 token。这样供体在 H 处能保留可读 checkpoint。不开 MTP 或卸载 connector 跳过末页丢弃时，去掉 `--donor-lookahead 2304`，只共享 H 个 token。接着用同一个 salt 发送完整输入。预热和种植缓存请求不计入统计。开启 `--warmup` 会先用首条输入生成一次，轮次之间交替执行顺序。
* 以服务返回的 `usage.prompt_tokens_details.cached_tokens` 为准。缺失、冷请求意外命中、命中长度偏离目标都中止该次采样，防止把缓存未命中当作热请求。先核对日志中的联合页边界、GDN checkpoint 是否保留、DP 路由，以及 MTP、卸载的额外回退规则。示例针对 2304 对齐，其他布局按实际边界修改 `--hits`。仅测冷路径可用 `--hits 0`。
* 脚本不会覆盖已有结果。报告不存输入明文和 salt，但包含输出和候选 token ID，请妥善保管。

## 2. 验证不同预填充预算

使用同一模型和输入，分别以 `--max-num-batched-tokens 32768` 和 `--max-num-batched-tokens 16384` 启动服务，其余条件保持一致。对大预算实例重跑上面的采样命令，替换为 `--prefill-budget 32768 --output oscar-32k.json`。比较两个实例在相同命中长度下的结果。

```sh
python tools/verify_oscar_paths.py compare oscar-32k.json oscar-16k.json --hits 0 0
python tools/verify_oscar_paths.py compare oscar-32k.json oscar-16k.json --hits 4608 4608
```

`--prefill-budget` 只记录服务配置，客户端不能单独指定某个请求的实际分块。若声明的预算是严格的每步上限，`min_prefill_steps_for_declared_budget` 给出按未命中 token 数推导的下界。对 20736-token 冷请求，16384 预算至少分两步，32768 预算允许一步完成。调度、对齐和资源限制可能导致更多分块。判断实际切点需核对引擎调度记录。

可用相同方法分别在 BF16、原 OSCAR 和探索分支上采样。不同布局共同支持的命中长度有限，优先比较冷请求，再选取两边都能实际命中的边界。跨服务的模型别名可以不同，需自行确认底层权重、词表和 token ID 语义一致。

## 3. 如何读报告

`cold_vs_warm` 逐个命中长度与冷缓存配对。比较时自动核对输入摘要、顺序、重复次数、输出长度上限和 logprobs 设置。

* `identical_outputs / count` 给出完整生成 ID 序列一致的请求数。`first_diff_zero_based` 是第一个分叉位置，从 0 开始。
* 在两边输入历史完全相同的生成步上，对比服务返回的候选 ID 集合交并比和共同候选最大绝对 logprob 差。包含首次输出分叉这一步，之后的生成上下文已经不同，停止比较。没有共同候选时该差值为 null。候选可能包含 vLLM 额外返回的采样 token。该指标不能代表全词表 KL、PPL 或任务准确率。
* 没有请求 `prompt_logprobs`。vLLM 0.30 在这个参数存在时默认跳过前缀缓存读取。工具仅比较固定输入后的贪心生成，不声称读到了 KV 内容或能判断缓存张量逐字节相同。
* `median_ttft_ms` 统计发出请求至带首个生成 token 的 SSE 事件到达客户端的中位数，包含连接、网络和 logprobs 的成本。该工具用于配对诊断。高并发吞吐仍应使用相同数据集和并发配置做独立基准，不在性能压测中开启返回 logprobs。
