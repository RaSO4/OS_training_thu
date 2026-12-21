# 阶段四：自研 GPT 引擎跑在 k3_aiRuntime 上

不再用 llama.cpp，自己写了一个用户态推理二进制 `k3_gpt`，通过
`k3_aiRuntime → /dev/k3_airunner → k3_aiScheduler → k3_kernel_backend` 提交
算子图，在 A100 核上算（MatMul 走 IME `smt.vfwmadot`，其余走 RVV）。

## 模型

TinyStories-8M（真·GPT-2 系，GPT-Neo 实现）：8 层、16 头、d=256、ff=1024、
词表 50257、FP16 权重 38 MB。前向等价 GPT-2（learned 位置编码、LN、
causal 注意力，attention 不做 1/√d 缩放）；本地窗口 256 对短上下文无影响。
权重从 HF 的 pytorch_model.bin 导成 `model.bin`（f16 + 36 字节头）。

## 算子映射（全部 PREFER_A100，pin core 9）

- embedding：`GATHER(wte, ids)` + `ADD(wpe)`
- LayerNorm：`MAT_MUL(x, ones)` 求均值 → `SCALE(1/d)` → `SUB` 中心化 →
  `RMS_NORM(weight)` → `ADD(bias)`（没改 backend，用现有算子组合）
- QKV/O/MLP 线性层：`MAT_MUL`（weight 转置，走 A100 IME）
- 多头注意力：`MAT_MUL` 用 batch + stride 一次算 16 个头的 QKᵀ 和 attn·V
- causal mask + softmax：`SOFTMAX(axis=2, scale=1.0)` 第二输入是 `[1,T,T]` mask
- GELU：quick-gelu，`SCALE(1.702x)` → `SIGMOID` → `MUL`
- 每生成一个 token 组一张 ~224 节点的图，一次 submit 等 completion；
  logits 读回用户态 argmax。没有 KV cache，每步重算全上下文。

## 修的内核问题

kernel alias 同步里用 `flush_tlb_range_all_cpus`：每次 map 给其余 15 个 CPU
发同步 IPI（实测 ~0.3 s/次），一张图 ~800 个 tensor → 几分钟一步。
`k3_airunner.rs` 的 `sync_kernel_alias_to_current_aspace` 改成仅本地
`flush_tlb_range`（计算都在同一核上）→ 一步 ~1.6 s。

## 结果

```
/root/k3_gpt /root/model.bin 7454,2402,257,640 16
ids: 7454,2402,257,640,11,612,373,257,1310,2576,3706,20037,13,1375,6151,284,711,2354,287,262
gen 16 tokens in 25.77 s
```

即 "Once upon a time, there was a little girl named Lily. She loved to play
outside in the" —— 与 host 侧 numpy 参考逐 token 一致（16/16），logits top5
与参考在 fp16 容差内一致。约 **0.62 token/s**（含无 KV cache 的全上下文重算，
每步 ~1.6 s）；对比 llama.cpp CPU backend 的 0.00~0.03 t/s。

## 已知问题 / 待完成

- 同一 boot 里第一次跑完后再跑第二次，提交会挂住（疑似 scheduler worker 丢唤醒）；重启即可。
- 模型加载（读 38 MB）要 1~2 分钟。
- **待完成事项**：把 LAYERNORM / GELU 做成 backend 原生 op（现在是组合/近似）。
- 可选：KV cache；X100 参与；多核并行。
