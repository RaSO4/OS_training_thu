# 阶段二：三后端算子与小 DAG

在阶段一能启动的基础上，让 `/dev/k3_airunner` 的提交通路真正工作，并在
X100 / A100 / CPU 三个后端上跑通主要算子和简单 DAG。

## 修的 bug

1. **BUILD_CHANNEL 参数 ABI 错位**：内核 `k3_airunner.rs` 里有一份自己拷的旧
   `K3AiChannelBuildParam`（`user_va, size_bytes, channel_count, ...`），而 k3x main 的
   `k3_ai_uabi::control` 版本前面多了 `abi_version` 和 `flags`。两边按不同布局解析同一块
   40 字节 → `BUILD_CHANNEL` 拿到的全是错字段。内核改为直接使用 `k3_ai_uabi::K3AiChannelBuildParam`
   并校验 `abi_version`。

2. **target hint 被写死**：`k3_kernel_backend/src/lib.rs` 的 `k3_run_kernel` 把 target
   固定成 `PREFER_A100`（作者留下的临时 patch），X100/CPU 的 hint 全被忽略。改为透传
   `desc.target_hint`。

3. **InstructionPageFault 的 stval 非 canonical**：在 A100 核上用户态取指缺页时 `stval`
   会出现 `0xffffff0000xxxxxx` 形式（低位与 sepc 一致、高位不对），内核拿它查 VMA 查不到
   → 正常的按需分页被当成非法地址 SIGSEGV。按作者后续分支的修法：对 InstructionPageFault
   的 stval 按 Sv39 做符号扩展（`components/axcpu/src/riscv/uspace.rs`）。

## 发现

- **A100 奇数核能跑 IME，偶数核不行**：同一段用户态 `smt.vfwmadot` 探针，
  core 9/11/13/15 正常出结果，core 8/10/12/14 直接 IllegalInstruction（板载 Linux 上
  cpu15 同样正常）。vlenb 都是 128。测试因此固定 pin 到 core 9。
- **从 core 0 pin 回 core 9 会挂住**：`sched_setaffinity` 触发跨核迁移后不再返回。
  测试顺序改为先在 core 9 上做完 CPU/A100 的测试，再切到 core 0 做 X100 的测试，不迁回。
- `PREFER_X100` 的 MAT_MUL 按设计返回 `UnsupportedOp`（没有静默回退 CPU）。

## 测试结果（真板，core 9 = A100 / core 0 = X100）

| 算子 | PREFER_CPU | PREFER_X100 | PREFER_A100 |
| --- | --- | --- | --- |
| MAT_MUL（2x3 @ 3x2 FP16） | ok | UnsupportedOp（预期） | ok（CPU 与 A100 结果一致） |
| ADD | ok | ok | ok |
| SILU | ok | ok | ok |
| SOFTMAX | ok | ok | ok |
| RMS_NORM | ok | ok | ok |
| DAG：`matmul || add -> add`（菱形） | — | — | ok |
| DAG：`add -> silu` | — | ok | — |

`k3_test` 输出 `k3_test: three-backend op and DAG tests passed`，exit 0。

## 复现

```bash
source ../env.sh
cd tgoskits && cargo starry build --config /data/codes/OS-train/tmp/k3-info.toml --smp 16
cd ../k3x-HERA-RT/k3_test && cargo build --release
# 两个产物传到板子 /root 后：load scsi 启动 StarryOS，然后 /root/k3_test
```
