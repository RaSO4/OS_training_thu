# hera-rt — 以 k3x-HERA-RT 文档为基准的干净源码目录

本目录是 2026-12-22 依据 https://dirinkbottle.github.io/k3x-HERA-RT/ （how_to_use 等页）重新拉取的**基准项目源码**，
不包含此前任何本地修改/个人产物。用 git 保管，作为后续工作的起点。

## 内容（按 how_to_use 要求：两仓库必须同级）

| 目录 | 上游 | 分支/commit |
|---|---|---|
| `k3x-HERA-RT/` | github.com/Dirinkbottle/k3x-HERA-RT | main @ `8f77001e159522b642caf49b981dfe0f109d0183`（2026-09-14） |
| `tgoskits/` | github.com/Dirinkbottle/tgoskits | dev @ `4b232082d9cc37a286d2993d5302583ec98b0212`（2026-07-01） |
| `docs-k3x-site.md` | https://dirinkbottle.github.io/k3x-HERA-RT/ | 文档站点文字快照（introduction / system-design / how_to_use / information / progress / design-topic-analysis） |

说明：为做单一 git 仓库管理，两个上游仓库的 `.git` 已去掉（纯工作树，commit 号记录在上表）；
tgoskits 树由本地已有的 dev 分支 git 仓库 `git archive 4b23208` 导出（与 upstream 一致），
k3x-HERA-RT 为 2026-12-22 经 gh-proxy 新鲜 clone 的 main。

## 文档给出的基准使用方式（how_to_use）

```bash
# 依赖：nightly Rust + targets
rustup default nightly
rustup target add riscv64gc-unknown-linux-musl
rustup target add riscv64gc-unknown-none-elf

# QEMU
cd tgoskits && cargo starry qemu --arch riscv64

# K3 真板：构建内核（默认开启 k3-ufs / k3-gmac(开发中) / k3_airunner / /proc/set_ai_thread）
cd tgoskits && cargo starry build --config os/StarryOS/configs/board/spacemitk3-com260kit.toml
# 产物 target/riscv64gc-unknown-linux-musl/release/starryos.bin
# U-Boot fastboot stage 内核(0x140000000,32MiB) + dtb(0x138000000,8MiB) -> booti 0x140000000 - 0x138000000
```
