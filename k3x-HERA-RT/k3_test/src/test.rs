//! 板端 FP16 图提交与 tensor 生命周期测试。

use std::sync::atomic::{AtomicU32, Ordering};

use k3_ai_runtime::fronted::{
    AiDtype, AiKernelDesc, AiRuntimeErr, AiTargetHint, BackendErr, BinaryAttr, DimSize, ElemStride,
    GraphManager, KernelOp, MatMulAttr, OpFlags, RmsNormAttr, SoftmaxAttr, Tensor, TensorAxis,
    TensorCount, TensorManager, UnaryAttr, UserToken,
    kd_uring::{UringChannel, build_channel, submit_graph, wait_graph_complete},
};

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
}

static NEXT_TOKEN: AtomicU32 = AtomicU32::new(1);

pub fn pin_core(core: usize) {
    let mut mask = [0u8; 2];
    mask[core / 8] |= 1 << (core % 8);
    let ret = unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) };
    assert_eq!(ret, 0, "sched_setaffinity to core {core} failed");
}

/// 使用 `AUTO`（归一化到 A100）执行一次 FP16 MatMul，并验证 COW 映射保活。
pub fn test_f16_cow_live() {
    let channel = build_channel().expect("failed to build /dev/k3_airunner channel");
    let output = submit_f16_matmul(&channel, AiTargetHint::AUTO, true);
    assert_eq!(output, [0x4400, 0x4500, 0x4900, 0x4980]);
    println!("FP16 COW lifetime test PASS");
}

/// 在指定 target 提交 `2x3 @ 3x2` FP16 MatMul。
pub fn submit_f16_matmul(
    channel: &UringChannel,
    target: AiTargetHint,
    drop_inputs_before_wait: bool,
) -> [u16; 4] {
    let tensor_mgr = TensorManager::new();
    let mut lhs = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 3])
        .expect("alloc FP16 lhs failed");
    let mut rhs = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[3, 2])
        .expect("alloc FP16 rhs failed");
    let output = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc FP16 output failed");
    write_f16(&mut lhs, &[0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600]);
    write_f16(&mut rhs, &[0x3c00, 0x0000, 0x0000, 0x3c00, 0x3c00, 0x3c00]);

    let desc = AiKernelDesc::new_with_op(
        KernelOp::MAT_MUL,
        &matmul_attr(),
        target,
        TensorCount::new(2),
        TensorCount::new(1),
        &[lhs.desc(), rhs.desc(), output.desc()],
    );
    let mut graph = GraphManager::new();
    graph
        .push_kernel_no_depend(desc)
        .expect("push FP16 MatMul node failed");
    let blob = graph.freeze().expect("freeze FP16 MatMul graph failed");
    let entry = blob.submit_entry(UserToken::new(1));
    submit_graph(channel, &entry).expect("submit FP16 MatMul graph failed");

    if drop_inputs_before_wait {
        drop(lhs);
        drop(rhs);
        drop(tensor_mgr);
        drop(blob);
        drop(graph);
    }
    wait_graph_complete(&entry, channel).expect("FP16 MatMul graph execution failed");
    read_f16(&output).try_into().expect("expected four FP16 output values")
}

pub fn test_matmul_x100(channel: &UringChannel) {
    pin_core(0);
    let tensor_mgr = TensorManager::new();
    let mut lhs = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 3])
        .expect("alloc FP16 lhs failed");
    let mut rhs = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[3, 2])
        .expect("alloc FP16 rhs failed");
    let output = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc FP16 output failed");
    write_f16(&mut lhs, &[0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600]);
    write_f16(&mut rhs, &[0x3c00, 0x0000, 0x0000, 0x3c00, 0x3c00, 0x3c00]);
    let desc = AiKernelDesc::new_with_op(
        KernelOp::MAT_MUL,
        &matmul_attr(),
        AiTargetHint::PREFER_X100,
        TensorCount::new(2),
        TensorCount::new(1),
        &[lhs.desc(), rhs.desc(), output.desc()],
    );
    let err = submit_desc(channel, desc).expect_err("X100 MatMul should be rejected");
    assert_eq!(
        err,
        AiRuntimeErr::GraphExecutionFailed {
            node_id: 0,
            op: KernelOp::MAT_MUL.0,
            backend_err: BackendErr::UnsupportedOp as u8,
        }
    );
    println!("PREFER_X100 MAT_MUL -> UnsupportedOp ok");
}

pub fn test_add(channel: &UringChannel, target: AiTargetHint) {
    let tensor_mgr = TensorManager::new();
    let mut lhs = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc lhs failed");
    let mut rhs = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc rhs failed");
    let output = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc output failed");
    write_f16(&mut lhs, &[0x3c00, 0x4000, 0x4200, 0x4400]);
    write_f16(&mut rhs, &[0x3800, 0x3800, 0x3800, 0x3800]);
    let attr = BinaryAttr::default();
    let desc = AiKernelDesc::new_with_op(
        KernelOp::ADD,
        &attr,
        target,
        TensorCount::new(2),
        TensorCount::new(1),
        &[lhs.desc(), rhs.desc(), output.desc()],
    );
    submit_desc(channel, desc).expect("ADD failed");
    assert_close(&format!("{target:?} ADD"), &read_f16(&output), &[1.5, 2.5, 3.5, 4.5], 0.01);
}

pub fn test_silu(channel: &UringChannel, target: AiTargetHint) {
    let tensor_mgr = TensorManager::new();
    let mut input = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc input failed");
    let output = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc output failed");
    write_f16(&mut input, &[0x3c00, 0xc000, 0x0000, 0x4200]);
    let attr = UnaryAttr::default();
    let desc = AiKernelDesc::new_with_op(
        KernelOp::SILU,
        &attr,
        target,
        TensorCount::new(1),
        TensorCount::new(1),
        &[input.desc(), output.desc()],
    );
    submit_desc(channel, desc).expect("SILU failed");
    let expect: Vec<f32> = [1.0_f32, -2.0, 0.0, 3.0]
        .iter()
        .map(|x| x / (1.0 + (-x).exp()))
        .collect();
    assert_close(&format!("{target:?} SILU"), &read_f16(&output), &expect, 0.01);
}

pub fn test_softmax(channel: &UringChannel, target: AiTargetHint) {
    let tensor_mgr = TensorManager::new();
    let mut input = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 3])
        .expect("alloc input failed");
    let output = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 3])
        .expect("alloc output failed");
    write_f16(&mut input, &[0x3c00, 0x4000, 0x4200, 0xbc00, 0x0000, 0x3c00]);
    let attr = SoftmaxAttr {
        axis: TensorAxis::new(-1),
        scale: 1.0,
        ..Default::default()
    };
    let desc = AiKernelDesc::new(
        &attr,
        target,
        TensorCount::new(1),
        TensorCount::new(1),
        &[input.desc(), output.desc()],
    );
    submit_desc(channel, desc).expect("SOFTMAX failed");
    let rows = [[1.0_f32, 2.0, 3.0], [-1.0, 0.0, 1.0]];
    let expect: Vec<f32> = rows
        .iter()
        .flat_map(|row| {
            let e: Vec<f32> = row.iter().map(|v| v.exp()).collect();
            let sum: f32 = e.iter().sum();
            e.into_iter().map(move |v| v / sum).collect::<Vec<_>>()
        })
        .collect();
    assert_close(&format!("{target:?} SOFTMAX"), &read_f16(&output), &expect, 0.01);
}

pub fn test_rmsnorm(channel: &UringChannel, target: AiTargetHint) {
    let tensor_mgr = TensorManager::new();
    let mut input = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 4])
        .expect("alloc input failed");
    let mut weight = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc weight failed");
    let output = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 4])
        .expect("alloc output failed");
    write_f16(&mut input, &[0x3c00, 0x4000, 0x4200, 0x4400, 0x4000, 0x4400, 0x4600, 0x4800]);
    write_f16(&mut weight, &[0x3c00, 0x3c00, 0x3c00, 0x3c00]);
    let attr = RmsNormAttr {
        hidden_size: DimSize::new(4),
        eps: 1.0e-5,
        ..Default::default()
    };
    let desc = AiKernelDesc::new(
        &attr,
        target,
        TensorCount::new(2),
        TensorCount::new(1),
        &[input.desc(), weight.desc(), output.desc()],
    );
    submit_desc(channel, desc).expect("RMS_NORM failed");
    let rows = [[1.0_f32, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]];
    let expect: Vec<f32> = rows
        .iter()
        .flat_map(|row| {
            let mean: f32 = row.iter().map(|v| v * v).sum::<f32>() / 4.0;
            let scale = 1.0 / (mean + 1.0e-5).sqrt();
            row.iter().map(move |v| v * scale).collect::<Vec<_>>()
        })
        .collect();
    assert_close(&format!("{target:?} RMS_NORM"), &read_f16(&output), &expect, 0.01);
}

pub fn test_dag_a100(channel: &UringChannel) {
    pin_core(9);
    let tensor_mgr = TensorManager::new();
    let mut x = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 3])
        .expect("alloc x failed");
    let mut w = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[3, 2])
        .expect("alloc w failed");
    let mut x2 = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc x2 failed");
    let mut bias = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc bias failed");
    let ta = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc ta failed");
    let tb = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc tb failed");
    let out = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[2, 2])
        .expect("alloc out failed");
    write_f16(&mut x, &[0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600]);
    write_f16(&mut w, &[0x3c00, 0x0000, 0x0000, 0x3c00, 0x3c00, 0x3c00]);
    write_f16(&mut x2, &[0x3c00, 0x3c00, 0x3c00, 0x3c00]);
    write_f16(&mut bias, &[0x3c00, 0x4000, 0x4200, 0x4400]);
    let matmul = AiKernelDesc::new_with_op(
        KernelOp::MAT_MUL,
        &matmul_attr(),
        AiTargetHint::PREFER_A100,
        TensorCount::new(2),
        TensorCount::new(1),
        &[x.desc(), w.desc(), ta.desc()],
    );
    let branch = AiKernelDesc::new_with_op(
        KernelOp::ADD,
        &BinaryAttr::default(),
        AiTargetHint::PREFER_A100,
        TensorCount::new(2),
        TensorCount::new(1),
        &[x2.desc(), bias.desc(), tb.desc()],
    );
    let join = AiKernelDesc::new_with_op(
        KernelOp::ADD,
        &BinaryAttr::default(),
        AiTargetHint::PREFER_A100,
        TensorCount::new(2),
        TensorCount::new(1),
        &[ta.desc(), tb.desc(), out.desc()],
    );
    let mut graph = GraphManager::new();
    let a = graph.push_kernel_no_depend(matmul).expect("push matmul failed");
    let b = graph.push_kernel_no_depend(branch).expect("push branch failed");
    graph
        .push_kernel_depend_many(&[a, b], join)
        .expect("push join failed");
    submit_graph_mgr(channel, &graph).expect("A100 DAG failed");
    assert_close("PREFER_A100 dag", &read_f16(&out), &[6.0, 8.0, 14.0, 16.0], 0.01);
}

pub fn test_dag_x100(channel: &UringChannel) {
    pin_core(0);
    let tensor_mgr = TensorManager::new();
    let mut x = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc x failed");
    let mut y = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc y failed");
    let mid = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc mid failed");
    let out = tensor_mgr
        .alloc_tensor(AiDtype::F16, &[4])
        .expect("alloc out failed");
    write_f16(&mut x, &[0x3c00, 0xc000, 0x0000, 0x4200]);
    write_f16(&mut y, &[0x3c00, 0x3c00, 0x3c00, 0x3c00]);
    let add = AiKernelDesc::new_with_op(
        KernelOp::ADD,
        &BinaryAttr::default(),
        AiTargetHint::PREFER_X100,
        TensorCount::new(2),
        TensorCount::new(1),
        &[x.desc(), y.desc(), mid.desc()],
    );
    let silu = AiKernelDesc::new_with_op(
        KernelOp::SILU,
        &UnaryAttr::default(),
        AiTargetHint::PREFER_X100,
        TensorCount::new(1),
        TensorCount::new(1),
        &[mid.desc(), out.desc()],
    );
    let mut graph = GraphManager::new();
    let a = graph.push_kernel_no_depend(add).expect("push add failed");
    graph.push_kernel_depend(a, silu).expect("push silu failed");
    submit_graph_mgr(channel, &graph).expect("X100 DAG failed");
    let expect: Vec<f32> = [1.0_f32, -2.0, 0.0, 3.0]
        .iter()
        .map(|v| {
            let s = v + 1.0;
            s / (1.0 + (-s).exp())
        })
        .collect();
    assert_close("PREFER_X100 dag", &read_f16(&out), &expect, 0.01);
}

fn matmul_attr() -> MatMulAttr {
    MatMulAttr {
        m: DimSize::new(2),
        n: DimSize::new(2),
        k: DimSize::new(3),
        batch: DimSize::new(1),
        lhs_row_stride: ElemStride::new(3),
        lhs_col_stride: ElemStride::new(1),
        lhs_batch_stride: ElemStride::new(6),
        rhs_row_stride: ElemStride::new(2),
        rhs_col_stride: ElemStride::new(1),
        rhs_batch_stride: ElemStride::new(6),
        out_row_stride: ElemStride::new(2),
        out_col_stride: ElemStride::new(1),
        out_batch_stride: ElemStride::new(4),
        flags: OpFlags::new(0),
        accum_dtype: AiDtype::F32,
        reserved: [0; 3],
    }
}

fn submit_desc(channel: &UringChannel, desc: AiKernelDesc) -> Result<(), AiRuntimeErr> {
    let mut graph = GraphManager::new();
    graph
        .push_kernel_no_depend(desc)
        .expect("push kernel node failed");
    submit_graph_mgr(channel, &graph)
}

fn submit_graph_mgr(channel: &UringChannel, graph: &GraphManager) -> Result<(), AiRuntimeErr> {
    let blob = graph.freeze().expect("freeze graph failed");
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let entry = blob.submit_entry(UserToken::new(token));
    submit_graph(channel, &entry)?;
    wait_graph_complete(&entry, channel)
}

/// 将 FP16 bit-pattern 写入 tensor。
fn write_f16(tensor: &mut Tensor, values: &[u16]) {
    assert_eq!(tensor.dtype(), AiDtype::F16);
    assert_eq!(
        tensor.as_mut_slice().len(),
        values.len() * core::mem::size_of::<u16>()
    );
    for (bytes, value) in tensor.as_mut_slice().chunks_exact_mut(2).zip(values) {
        bytes.copy_from_slice(&value.to_ne_bytes());
    }
}

/// 从 FP16 tensor 读取 bit-pattern。
fn read_f16(tensor: &Tensor) -> Vec<u16> {
    assert_eq!(tensor.dtype(), AiDtype::F16);
    tensor
        .as_slice()
        .chunks_exact(2)
        .map(|bytes| u16::from_ne_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

fn assert_close(name: &str, got: &[u16], expect: &[f32], tol: f32) {
    assert_eq!(got.len(), expect.len(), "{name}: length mismatch");
    for (i, (&bits, &want)) in got.iter().zip(expect).enumerate() {
        let val = f16_to_f32(bits);
        assert!((val - want).abs() <= tol, "{name}[{i}]: got {val}, want {want}");
    }
    println!("{name} ok");
}
