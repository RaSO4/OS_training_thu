# 阶段三：llama.cpp 上板

zig 交叉编译的 llama-cli 之前在 StarryOS 上一启动就 abort / 静默退出。
定位下来是两个内核 bug，修完之后 C / C++ / std::thread 探针和 llama-cli
都能跑起来了。

## 修的 bug

1. **mmap 带 hint 的请求被错误拒绝**。zig 自带 malloc 用 `std::heap.SmpAllocator`：
   首次 `mmap(NULL, …)` 在 StarryOS 上拿到 `0x1000`（很低），之后它拿
   `上次地址 - len` 当地址 hint，下溢成 `0xfffffffffffe1000`，内核在 mmap 里
   对 `addr + length` 做了 checked_add 溢出检查 → 直接 EINVAL。
   非 `MAP_FIXED` 的 hint 本来就只是"建议地址"，不可用时应忽略它另找空闲区。
   `sys_mmap` 改为：只有 `MAP_FIXED*` 才按 addr 做范围校验，普通 hint 溢出就
   当作 0 处理。修完后 `malloc(8)`→`malloc(48)` 能连续成功，`std::thread`
   不再抛 `bad_alloc`。

2. **InstructionPageFault 的 stval 非 canonical**（阶段二修的）：zig 二进制
   取指缺页时 stval 高位异常，被当成非法地址 SIGSEGV。按 Sv39 符号扩展后修复。

## 结果

- zig 编译的探针（printf / 裸 syscall / TLS / 异常 / std::thread）在 StarryOS 上全部正常。
- `/root/llama-cli --version` 正常输出 `version: 5.2.0-dev ... built with Clang 22.1.8`。
- `/root/llama-cli -m /root/gpt2.gguf -p "Hello" -n 16`：模型加载完成
  （banner：`model /root/gpt2.gguf, ftype Q2_K, modalities text`），进入聊天界面。
- `/root/llama-bench -m /root/gpt2.gguf -p 8 -n 8 -r 1`：

  | model | size | params | backend | threads | test | t/s |
  | --- | --- | --- | --- | --- | --- | --- |
  | gpt2 0.1B Q2_K - Medium | 74.24 MiB | 163.04 M | CPU | 8 | pp8 | 0.03 ± 0.00 |
  | gpt2 0.1B Q2_K - Medium | 74.24 MiB | 163.04 M | CPU | 1 | pp4 | 0.03 ± 0.00 |
  | gpt2 0.1B Q2_K - Medium | 74.24 MiB | 163.04 M | CPU | 8 | tg4 | 0.00 ± 0.00 |

  很慢（约 30 秒/token），换线程数没变化。模型加载本身也要十几到几十分钟。

## 复现

```bash
# /root 下放 llama-cli、llama-bench、gpt2.gguf（GPT-2 124M Q2_K）
/root/llama-cli --version
/root/llama-bench -m /root/gpt2.gguf -p 8 -n 8 -r 1
```
