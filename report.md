# K3x 上的异构算子调度框架





## 1. 概述

- 上游仓库：https://dirinkbottle.github.io/k3x-HERA-RT/
- 平台：BananaPi BPI-SM10（SpacemiT K3，16 核 RISC-V，X100 + A100 异构核）
- 目标：在 k3x 芯片上跑通 gpt 推理
- 实验的过程和结果：
  - 修复了内核启动、UAPI/ABI、缺页、mmap、TLB 同步等等多处 bug；
  - 在 X100/A100/CPU 三种后端上，编写算子库，跑通用户态提交 DAG 内核态分发的 pipeline 并测试
  - 编译并跑通板上（CPU backend）的 llama.cpp ，推理 gpt2 124M，但吞吐比较低
  - 与AI协作，放弃 llama.cpp，写了一个当前 k3x 算子库原生的轻量推理引擎 `k3_gpt` ，并在 A100 核上以约**0.62 token/s** 跑通 TinyStories-8M



## 2. 系统架构

```
k3_gpt / k3_test / llama.cpp
        │  （用户态，k3_aiRuntime：TensorManager / GraphManager / uring）
        ▼
   /dev/k3_airunner          （内核驱动：拷贝 graph blob、映射用户 buffer）
        ▼
   k3_aiScheduler            （拓扑排序、ready 队列、worker）
        ▼
   k3_kernel_backend         （按 KernelOp + AiTargetHint 分发）
   ├── PREFER_CPU   CPU fallback
   ├── PREFER_X100  X100 核（RVV/IME，MAT_MUL 暂不支持）
   └── PREFER_A100  A100 核（MatMul 走 IME `smt.vfwmadot`，其余 RVV）
```

用户态负责算子语义与图构建，内核只看到不透明 DAG（节点依赖、backend candidate、tensor 描述）。
`k3_aiUabi` 是两边共享的稳定 ABI。

## 3. 分阶段工作与结果

### 阶段一：基线编译与启动（docs/01-bringup.md）

基线组合直接编不过也起不来，修复：

| 问题 | 修复 |
|---|---|
| kernel `Cargo.toml` 依赖路径写死作者机器 `/home/inkbottle/...` | 改为相对路径 |
| 新版 cargo 不认 camelCase crate 名 | `k3_aiScheduler`/`k3_aiUabi` → `k3_ai_scheduler`/`k3_ai_uabi` |
| k3x main 与 tgoskits dev 接口不匹配（34 个编译错误） | 对齐 `K3SchedulerOps`、UABI newtype 取值，实现 `StarryWaitQueue`，`spawn_thread_on_core` 按传入 core 绑亲和性 |
| `socket.rs` 类型推导失败 | `IPPROTO_TCP as _` → `as u32` |
| PXA UART 时钟按 24MHz 算分频，控制台乱码 | 改用实际 ~14.7MHz（`PXA_DEFAULT_CLOCK`） |
| DTB bootargs 中 `root=PARTUUID` 与本板 UFS 分区不符，内核 panic | 等长替换为本板 UFS 的两个 PARTUUID |

**结果**：smp=16 启动，UFS rootfs 挂载成功进入 `root@starry`，`nproc`=16，
`/dev/k3_airunner`、`/proc/set_ai_thread` 均存在。

### 阶段二：三后端算子与小 DAG（docs/02-three-backends.md）

修复：

1. **BUILD_CHANNEL 参数 ABI 错位**：内核自带一份旧版 `K3AiChannelBuildParam`，与 k3x 版本的
   字段布局不同（新版多了 `abi_version`/`flags`），40 字节被两边按不同格式解析。
   内核改为直接使用 `k3_ai_uabi::K3AiChannelBuildParam` 并校验 `abi_version`。
2. **target hint 写死**：`k3_kernel_backend::k3_run_kernel` 把 target 固定为 `PREFER_A100`，
   改为透传 `desc.target_hint`。
3. **InstructionPageFault 的 `stval` 非 canonical**：A100 核取指缺页时 `stval` 高位异常，
   按 Sv39 符号扩展后修复（`axcpu/src/riscv/uspace.rs`）。

测试结果（真板，core 9 = A100，core 0 = X100）：

| 算子 | PREFER_CPU | PREFER_X100 | PREFER_A100 |
|---|---|---|---|
| MAT_MUL（FP16） | ok | UnsupportedOp（预期，无静默回退） | ok（与 CPU 结果一致） |
| ADD / SILU / SOFTMAX / RMS_NORM | ok | ok | ok |
| DAG `matmul \|\| add -> add` | — | — | ok |
| DAG `add -> silu` | — | ok | — |

`k3_test` 输出 `three-backend op and DAG tests passed`，exit 0。

### 阶段三：llama.cpp 上板（docs/03-llama-cpp.md）

zig 交叉编译的 llama-cli 启动即 abort，定位并修复两个内核 bug：

1. **mmap 带 hint 请求被错误拒绝**：zig `SmpAllocator` 构造的负向地址 hint
   （`0xfffffffffffe1000`）触发 `addr + length` 溢出检查被 EINVAL。
   非 `MAP_FIXED*` 的 hint 只是建议地址，改为溢出时忽略（当作 0），仅 `MAP_FIXED*` 做范围校验。
2. InstructionPageFault `stval` 符号扩展（阶段二已修）。

**结果**：zig 编译的 C/C++/TLS/异常/`std::thread` 探针全部正常；`llama-cli --version`
正常；能加载 GPT-2 Q2_K (124M) 进入聊天界面。`llama-bench` 实测：
pp8 0.03 t/s（8 线程）、pp4 0.03 t/s（1 线程）、tg4 0.00 t/s —— 约 30 秒/token，
加线程无变化；模型加载需十几到几十分钟。

### 阶段四：自研 GPT 引擎 k3_gpt（docs/04-gpt-engine.md）

用户态推理二进制 `k3_gpt`（`k3x-HERA-RT/k3_gpt`，单文件 589 行），全部算子以
`PREFER_A100` 提交，pin core 9。

- **模型**：TinyStories-8M（GPT-Neo/GPT-2 系）8 层、16 头、d=256、ff=1024、词表 50257，
  FP16 权重 38 MB，导出为 `model.bin`（f16 + 36 字节头）。
- **算子映射**（全部复用现有 backend）：
  - embedding：`GATHER` + `ADD`
  - LayerNorm：`MAT_MUL(ones)` 均值 → `SCALE` → `SUB` → `RMS_NORM` → `ADD`（组合实现）
  - QKV/O/MLP：`MAT_MUL`（A100 IME）
  - 多头注意力：batch + stride 一次算 16 头的 QKᵀ 与 attn·V
  - causal mask + softmax：`SOFTMAX` 第二输入 `[1,T,T]` mask
  - GELU：quick-gelu `SCALE(1.702x) → SIGMOID → MUL`
- **内核修复**：kernel alias 同步原用 `flush_tlb_range_all_cpus`，每次 map 给其余 15 核发
  IPI（~0.3 s/次），一张图 ~800 个 tensor → 一步数分钟。改为仅本地 `flush_tlb_range`
  （计算都在同一核）后，单步 ~1.6 s。
- **执行方式**：每生成一个 token 组一张 ~224 节点图、一次 submit 等 completion，
  logits 读回用户态 argmax；无 KV cache，每步重算全上下文。

**结果**：

```
/root/k3_gpt /root/model.bin 7454,2402,257,640 16
gen 16 tokens in 25.77 s
```

输出 "Once upon a time, there was a little girl named Lily. She loved to play outside in the"，
16/16 token 与 host 侧 numpy 参考一致，logits top5 在 fp16 容差内一致，约 **0.62 token/s**。

## 4. 发现与已知问题

- **A100 奇数核能跑 IME，偶数核不行**：core 9/11/13/15 正常，8/10/12/14 报 IllegalInstruction。
  测试固定 pin core 9。
- **从 core 0 pin 回 core 9 会卡死**：跨核迁移后 `sched_setaffinity` 不返回；测试顺序改为
  不迁回。
- **同一 boot 内第二次运行 k3_gpt 提交会挂住**（疑似 scheduler worker 丢唤醒），重启绕开。
- 模型加载（38 MB）需 1~2 分钟。
- LayerNorm/GELU 为组合/近似实现，未做原生 op；attention 无 1/√d 缩放（与参考一致）；
  无 KV cache，每步全上下文重算。
- llama.cpp（GPT-2 124M Q2_K）与 k3_gpt（TinyStories-8M）不是同一模型，上表的速度对比
  仅作量级参考；真正可比的是：llama.cpp 走 CPU backend 0.00~0.03 t/s，
  k3_gpt 走 A100 IME 约 0.62 token/s。

## 5. 结论与待完成

本次实验把 K3 真板上的 AI 推理链路从"编不过、起不来"推进到"可端到端跑通"：
内核侧修了启动/ABI/缺页/mmap/TLB 五类问题，用户态跑通了 CPU/X100/A100 三后端算子与 DAG，
并自研 `k3_gpt` 在 `k3_aiRuntime` 上完成 TinyStories-8M 逐 token 一致的推理。
待完成：LAYERNORM/GELU 原生 op、KV cache、X100 参与计算、多核并行，以及排查二次运行挂死问题。

## 6. 复现

```bash
# 工具链：nightly Rust + riscv64gc-unknown-linux-musl + riscv64gc-unknown-none-elf
source ../env.sh

# 内核
cd tgoskits
cargo starry build --config os/StarryOS/configs/board/spacemitk3-com260kit.toml --smp 16
# 产物 target/riscv64gc-unknown-linux-musl/release/starryos.bin
# 启动：fastboot stage 内核(0x140000000,32MiB) + dtb(0x138000000,8MiB) -> booti 0x140000000 - 0x138000000
# （或 TFTP：内核 0x102200000，dtb 0x110000000）

# 测试与推理（板端）
cd k3x-HERA-RT/k3_test && cargo build --release   # /root/k3_test
cd k3x-HERA-RT/k3_gpt  && cargo build --release   # /root/k3_gpt
/root/k3_gpt /root/model.bin 7454,2402,257,640 16
```

## 附录：实验改动文件清单

| 提交 | 日期 | 改动 |
|---|---|---|
| `432662c` fix | 11-30 | 阶段一：Cargo.toml 依赖路径、`k3_airunner.rs` 接口对齐、`socket.rs`、`pxa_uart.rs`、DTB PARTUUID |
| `cc24fd7` test | 12-07 | 阶段二：`k3_ai_uabi::K3AiChannelBuildParam` + abi 校验、target hint 透传、`uspace.rs` stval 符号扩展、`k3_test` 扩展 |
| `4d793c9` fix | 12-14 | 阶段三：`mmap.rs` 非 FIXED hint 溢出处理 |
| `77f692e` gpt | 12-21 | 阶段四：新增 `k3_gpt`；`k3_airunner.rs` 改为本地 `flush_tlb_range` |
| `c6893fa` baseline | — | 两上游仓库纯工作树基线 |

详细过程见 `docs/` 下四篇阶段文档。

