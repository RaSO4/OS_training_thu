# OS 训练项目：StarryOS on SpacemiT K3

在 BananaPi BPI-SM10（SpacemiT K3，16 核 RISC-V）上跑 StarryOS + k3x-HERA-RT 的分阶段记录：
从基线编译启动，到打通 `/dev/k3_airunner` 的三后端算子，把 llama.cpp 搬上板，
最后用自研 GPT 推理引擎 `k3_gpt` 跑在 `k3_aiRuntime` 上。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `k3x-HERA-RT/` | 用户态 AI runtime（`k3_aiRuntime`、`k3_kernel_backend`、`k3_test`、`k3_gpt` 等） |
| `tgoskits/` | StarryOS 内核与组件（含 `k3_airunner` 等 K3 适配） |
| `docs/` | 分阶段工作记录 |
| `docs-k3x-site.md` | k3x-HERA-RT 文档站点文字快照 |

## 阶段文档

1. [docs/01-bringup.md](docs/01-bringup.md) — 基线编译与启动修复：
   Cargo 依赖路径、`K3SchedulerOps`/UABI 接口对齐、`k3_airunner` 适配、PXA UART 时钟、DTB PARTUUID
2. [docs/02-three-backends.md](docs/02-three-backends.md) — 三后端（X100 / A100 / CPU）算子与小 DAG：
   `BUILD_CHANNEL` ABI 错位、target hint 透传、InstructionPageFault `stval` 符号扩展
3. [docs/03-llama-cpp.md](docs/03-llama-cpp.md) — llama.cpp 上板：
   `mmap` 带 hint 请求的溢出处理，llama-cli / llama-bench 实测
4. [docs/04-gpt-engine.md](docs/04-gpt-engine.md) — 自研 GPT 引擎：
   `k3_gpt` 在 A100 核上推理 TinyStories-8M，约 0.62 token/s（16/16 与参考一致）

## 基线来源

| 目录 | 上游 | 分支 / commit |
|---|---|---|
| `k3x-HERA-RT/` | github.com/Dirinkbottle/k3x-HERA-RT | main @ `8f77001`（2026-09-14） |
| `tgoskits/` | github.com/Dirinkbottle/tgoskits | dev @ `4b23208`（2026-07-01） |

上游文档：https://dirinkbottle.github.io/k3x-HERA-RT/ （文字快照见 `docs-k3x-site.md`）。
两个上游仓库以纯工作树并入（`.git` 已去除），作为初始基线 commit；
后续修复与新增（`k3_gpt` 等）以 commit 形式叠加在基线之上。

## 构建与启动

依赖 nightly Rust 及 `riscv64gc-unknown-linux-musl`、`riscv64gc-unknown-none-elf` 两个 target。

```bash
# QEMU
cd tgoskits && cargo starry qemu --arch riscv64

# K3 真板（默认开启 k3-ufs / k3-gmac / k3_airunner / /proc/set_ai_thread）
cd tgoskits && cargo starry build --config os/StarryOS/configs/board/spacemitk3-com260kit.toml
# 产物：target/riscv64gc-unknown-linux-musl/release/starryos.bin
# U-Boot fastboot stage 内核(0x140000000,32MiB) + dtb(0x138000000,8MiB) -> booti 0x140000000 - 0x138000000
```

各阶段的详细修复说明与复现步骤见 `docs/` 下的对应文档。
