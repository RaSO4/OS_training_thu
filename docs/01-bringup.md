# 阶段一：基线编译与启动修复

按 k3x-HERA-RT 文档 how_to_use 的指引，用 k3x-HERA-RT(main 8f77001) + tgoskits(dev 4b23208) 构建 StarryOS，
在 BananaPi BPI-SM10 上跑起来。基线组合直接编不过/起不来，修了下面这些。

## 修的 bug

1. kernel 依赖路径写死在作者机器上：`tgoskits/os/StarryOS/kernel/Cargo.toml` 里
   k3_aiUabi / k3_aiScheduler 的 path 是 `/home/inkbottle/...`，改成相对路径 `../../../../k3x-HERA-RT/...`。

2. 新版 cargo 不认 camelCase 的 crate 名：`k3_airunner.rs` 里 `k3_aiScheduler::` / `k3_aiUabi::`
   改成 crate 的 lib 名 `k3_ai_scheduler::` / `k3_ai_uabi::`。

3. k3x-HERA-RT main 和 tgoskits dev 的接口对不上（34 个编译错误）。main 的 `K3SchedulerOps`
   改成了 `new_wait_queue / current_core_id / spawn_thread_on_core`，UABI 字段也变成隐式 newtype。
   在 `k3_airunner.rs` 里：
   - 用 `ax_task::WaitQueue` 包了一个 `StarryWaitQueue` 实现 K3SchedulerWaitQueue
   - `current_core_id` 用 `this_cpu_id()`；`spawn_thread_on_core` 按传入的 core 绑亲和性（原来是写死 CPU10）
   - UserVa / ByteSize / TensorCount / DimCount / KernelVa 等按 newtype 取值（`.get()`, `.try_as_usize()`）
   - 删掉了旧 trait 的 `spawn_thread`

4. `syscall/net/socket.rs` 里 `IPPROTO_TCP as _` 类型推导失败，改成 `as u32`（UDP 同）。

5. K3 PXA UART 时钟用错了：DTS 里 `clock-frequency` 是 24MHz，但 UART 实际功能时钟约 14.7MHz
   （Linux 同款默认值）。按 24MHz 算的分频不对，tty 绑定控制台之后串口输出全是乱码。
   `drivers/ax-driver/src/serial/k3/pxa_uart.rs` 改成固定用 `PXA_DEFAULT_CLOCK`。

6. 板子 DTB 的 bootargs 里 `root=PARTUUID=...` 写的是作者那块板的 rootfs/ bootfs 分区 UUID，
   和本板 UFS 上实际分区对不上，内核直接 panic（configured root device was not found）。
   把 `os/StarryOS/configs/board/spacemit-k3-com260-ifx.dtb` 里的两个 PARTUUID 替换成本板 UFS 的
   （root=2f2a298d-...，bootfs=df5ba319-...，等长原地替换）。

另外：构建时 axbuild 会从 github 下载 aic8800 固件到 `components/aic8800/firmware/`，网络不通的话
需要先把那 8 个 bin 放好（逐个有 sha256 校验）。

## 构建 / 启动

```bash
source ../env.sh    # 工作区外层的自包含工具链
cd tgoskits
cargo starry build --config os/StarryOS/configs/board/spacemitk3-com260kit.toml --smp 16
# 产物 target/riscv64gc-unknown-linux-musl/release/starryos.bin
```

TFTP 启动：starryos.bin 放 0x102200000，spacemit-k3-com260-ifx.dtb 放 0x110000000，
`booti 0x102200000 - 0x110000000`。

## 结果

- smp = 16，UFS rootfs 挂上，进 `root@starry:/root #`。
- `nproc` = 16，`/dev/k3_airunner`、`/proc/set_ai_thread` 都在。
