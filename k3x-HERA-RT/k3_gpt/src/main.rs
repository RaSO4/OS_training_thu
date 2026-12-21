use k3_ai_runtime::fronted::{
    AiDtype, AiGraphNodeId, AiKernelDesc, AiTargetHint, AiTensorDesc, AiTensorFormat,
    AiTensorLayout, BinaryAttr, ByteSize, DimSize, ElemStride, GatherAttr, GraphManager, KernelOp,
    MatMulAttr, OpFlags, RmsNormAttr, SoftmaxAttr, TensorAxis, TensorCount, TensorFlags,
    TensorManager, UnaryAttr, UserToken, UserVa,
    kd_uring::{UringChannel, build_channel, submit_graph, wait_graph_complete},
};

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
}

fn pin_core(core: usize) {
    let mut mask = [0u8; 2];
    mask[core / 8] |= 1 << (core % 8);
    let ret = unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) };
    assert_eq!(ret, 0, "sched_setaffinity failed");
}

const TMAX: u32 = 32;

struct Cfg {
    v: u32,
    d: u32,
    l: u32,
    h: u32,
    ff: u32,
    ctx: u32,
    eps: f32,
}

struct LayerW {
    ln1_w: AiTensorDesc,
    ln1_b: AiTensorDesc,
    wq: AiTensorDesc,
    wk: AiTensorDesc,
    wv: AiTensorDesc,
    wo: AiTensorDesc,
    bo: AiTensorDesc,
    ln2_w: AiTensorDesc,
    ln2_b: AiTensorDesc,
    wfc: AiTensorDesc,
    bfc: AiTensorDesc,
    wproj: AiTensorDesc,
    bproj: AiTensorDesc,
}

struct Model {
    cfg: Cfg,
    wte: AiTensorDesc,
    wpe: AiTensorDesc,
    layers: Vec<LayerW>,
    lnf_w: AiTensorDesc,
    lnf_b: AiTensorDesc,
}

fn desc_at(base: usize, off: &mut usize, shape: &[u32]) -> AiTensorDesc {
    let elems: usize = shape.iter().map(|&x| x as usize).product();
    let bytes = elems * 2;
    let dims: Vec<DimSize> = shape.iter().map(|&x| DimSize::new(x)).collect();
    let d = AiTensorDesc::from_user_buffer(
        UserVa::new((base + *off) as u64),
        ByteSize::new(bytes as u64),
        AiDtype::F16,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        &dims,
        TensorFlags::new(0),
    );
    *off += bytes;
    d
}

fn view(d: &AiTensorDesc, shape: &[u32]) -> AiTensorDesc {
    let elems: usize = shape.iter().map(|&x| x as usize).product();
    let dims: Vec<DimSize> = shape.iter().map(|&x| DimSize::new(x)).collect();
    AiTensorDesc::from_user_buffer(
        d.user_va,
        ByteSize::new((elems * 2) as u64),
        AiDtype::F16,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        &dims,
        TensorFlags::new(0),
    )
}

fn load_model(file: &[u8], base: usize) -> Model {
    assert_eq!(&file[..8], b"K3GPT1\0\0");
    let rd32 = |i: usize| u32::from_le_bytes(file[i..i + 4].try_into().unwrap());
    let v = rd32(8);
    let d = rd32(12);
    let l = rd32(16);
    let h = rd32(20);
    let ff = rd32(24);
    let ctx = rd32(28);
    let eps = f32::from_le_bytes(file[32..36].try_into().unwrap());
    let payload = &file[36..];
    let mut off = 0usize;
    let wte = desc_at(base, &mut off, &[v, d]);
    let wpe = desc_at(base, &mut off, &[ctx, d]);
    let mut layers = Vec::new();
    for _ in 0..l {
        layers.push(LayerW {
            ln1_w: desc_at(base, &mut off, &[d]),
            ln1_b: desc_at(base, &mut off, &[d]),
            wq: desc_at(base, &mut off, &[d, d]),
            wk: desc_at(base, &mut off, &[d, d]),
            wv: desc_at(base, &mut off, &[d, d]),
            wo: desc_at(base, &mut off, &[d, d]),
            bo: desc_at(base, &mut off, &[d]),
            ln2_w: desc_at(base, &mut off, &[d]),
            ln2_b: desc_at(base, &mut off, &[d]),
            wfc: desc_at(base, &mut off, &[ff, d]),
            bfc: desc_at(base, &mut off, &[ff]),
            wproj: desc_at(base, &mut off, &[d, ff]),
            bproj: desc_at(base, &mut off, &[d]),
        });
    }
    let lnf_w = desc_at(base, &mut off, &[d]);
    let lnf_b = desc_at(base, &mut off, &[d]);
    assert_eq!(off, payload.len());
    Model { cfg: Cfg { v, d, l, h, ff, ctx, eps }, wte, wpe, layers, lnf_w, lnf_b }
}

struct ActBufs {
    x: usize,
    y: usize,
    emb: usize,
    l: usize,
    cl: usize,
    rl: usize,
    q: usize,
    k: usize,
    v: usize,
    t1: usize,
    t2: usize,
    t3: usize,
    f: usize,
    s: usize,
    p: usize,
    h1: usize,
    h2: usize,
    h3: usize,
    h4: usize,
    me: usize,
    me2: usize,
    ones: usize,
    mask: usize,
    logits: usize,
    ids: usize,
}

impl ActBufs {
    fn new(tmax: u32, d: u32, ff: u32, h: u32, v: u32) -> (Self, usize) {
        let td = (tmax as usize) * (d as usize) * 2;
        let thh = (h as usize) * (tmax as usize) * (tmax as usize) * 2;
        let tff = (tmax as usize) * (ff as usize) * 2;
        let tv = (tmax as usize) * (v as usize) * 2;
        let mut off = 0usize;
        let mut take = |n: usize| {
            let o = off;
            off += n;
            o
        };
        let x = take(td);
        let y = take(td);
        let emb = take(td);
        let l = take(td);
        let cl = take(td);
        let rl = take(td);
        let q = take(td);
        let k = take(td);
        let vv = take(td);
        let t1 = take(td);
        let t2 = take(td);
        let t3 = take(td);
        let f = take(td);
        let s = take(thh);
        let p = take(thh);
        let h1 = take(tff);
        let h2 = take(tff);
        let h3 = take(tff);
        let h4 = take(tff);
        let me = take(tmax as usize * 2);
        let me2 = take(tmax as usize * 2);
        let ones = take(d as usize * 2);
        let mask = take((tmax as usize) * (tmax as usize) * 2);
        let logits = take(tv);
        let ids = take(tmax as usize * 4);
        (
            Self { x, y, emb, l, cl, rl, q, k, v: vv, t1, t2, t3, f, s, p, h1, h2, h3, h4, me, me2, ones, mask, logits, ids },
            off,
        )
    }
}

fn mm_attr(
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    l: (u32, u32, u32),
    r: (u32, u32, u32),
    o: (u32, u32, u32),
    rhs_t: bool,
) -> MatMulAttr {
    MatMulAttr {
        m: DimSize::new(m),
        n: DimSize::new(n),
        k: DimSize::new(k),
        batch: DimSize::new(batch),
        lhs_row_stride: ElemStride::new(l.0),
        lhs_col_stride: ElemStride::new(l.1),
        lhs_batch_stride: ElemStride::new(l.2),
        rhs_row_stride: ElemStride::new(r.0),
        rhs_col_stride: ElemStride::new(r.1),
        rhs_batch_stride: ElemStride::new(r.2),
        out_row_stride: ElemStride::new(o.0),
        out_col_stride: ElemStride::new(o.1),
        out_batch_stride: ElemStride::new(o.2),
        flags: OpFlags::new(if rhs_t { 2 } else { 0 }),
        accum_dtype: AiDtype::F32,
        reserved: [0; 3],
    }
}

struct B<'a> {
    g: &'a mut GraphManager,
    last: Option<AiGraphNodeId>,
    t: u32,
    d: u32,
    hd: u32,
    eps: f32,
    x: AiTensorDesc,
    y: AiTensorDesc,
    emb: AiTensorDesc,
    l: AiTensorDesc,
    cl: AiTensorDesc,
    rl: AiTensorDesc,
    q: AiTensorDesc,
    k: AiTensorDesc,
    vv: AiTensorDesc,
    t1: AiTensorDesc,
    t2: AiTensorDesc,
    t3: AiTensorDesc,
    f: AiTensorDesc,
    s: AiTensorDesc,
    p: AiTensorDesc,
    h1: AiTensorDesc,
    h2: AiTensorDesc,
    h3: AiTensorDesc,
    h4: AiTensorDesc,
    me: AiTensorDesc,
    me2: AiTensorDesc,
    ones: AiTensorDesc,
    mask: AiTensorDesc,
}

impl B<'_> {
    fn node(&mut self, d: AiKernelDesc) {
        let id = match self.last {
            None => self.g.push_kernel_no_depend(d).expect("push failed"),
            Some(prev) => self.g.push_kernel_depend(prev, d).expect("push failed"),
        };
        self.last = Some(id);
    }

    fn matmul(&mut self, lhs: AiTensorDesc, rhs: AiTensorDesc, out: AiTensorDesc, attr: MatMulAttr) {
        let d = AiKernelDesc::new_with_op(
            KernelOp::MAT_MUL,
            &attr,
            AiTargetHint::PREFER_A100,
            TensorCount::new(2),
            TensorCount::new(1),
            &[lhs, rhs, out],
        );
        self.node(d);
    }

    fn bin(&mut self, op: KernelOp, a: AiTensorDesc, b: AiTensorDesc, o: AiTensorDesc) {
        let attr = BinaryAttr::default();
        let d = AiKernelDesc::new_with_op(
            op,
            &attr,
            AiTargetHint::PREFER_A100,
            TensorCount::new(2),
            TensorCount::new(1),
            &[a, b, o],
        );
        self.node(d);
    }

    fn unary(&mut self, op: KernelOp, attr: &UnaryAttr, a: AiTensorDesc, o: AiTensorDesc) {
        let d = AiKernelDesc::new_with_op(
            op,
            attr,
            AiTargetHint::PREFER_A100,
            TensorCount::new(1),
            TensorCount::new(1),
            &[a, o],
        );
        self.node(d);
    }

    fn ln(&mut self, x: AiTensorDesc, w: AiTensorDesc, bias: AiTensorDesc, out: AiTensorDesc) {
        let attr = mm_attr(self.t, 1, self.d, 1, (self.d, 1, 0), (1, 1, 0), (1, 1, 0), false);
        self.matmul(x, self.ones, self.me, attr);
        let ua = UnaryAttr {
            alpha: 1.0 / self.d as f32,
            beta: 0.0,
            ..Default::default()
        };
        self.unary(KernelOp::SCALE, &ua, self.me, self.me2);
        self.bin(KernelOp::SUB, x, self.me2, self.cl);
        let ra = RmsNormAttr {
            hidden_size: DimSize::new(self.d),
            eps: self.eps,
            ..Default::default()
        };
        let d = AiKernelDesc::new_with_op(
            KernelOp::RMS_NORM,
            &ra,
            AiTargetHint::PREFER_A100,
            TensorCount::new(2),
            TensorCount::new(1),
            &[self.cl, w, self.rl],
        );
        self.node(d);
        self.bin(KernelOp::ADD, self.rl, bias, out);
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

fn write_negs(buf: *mut u8, t: u32) {
    let neg: u16 = 0xfbff;
    for i in 0..t {
        for j in 0..t {
            let v: u16 = if j <= i { 0 } else { neg };
            unsafe {
                *(buf as *mut u16).add((i * t + j) as usize) = v;
            }
        }
    }
}

fn step(
    channel: &UringChannel,
    model: &Model,
    ab: &ActBufs,
    act_base: usize,
    ids: &[u32],
    token: u32,
) -> u32 {
    let t = ids.len() as u32;
    let d = model.cfg.d;
    let h = model.cfg.h;
    let hd = d / h;
    let ff = model.cfg.ff;
    let v = model.cfg.v;
    let eps = model.cfg.eps;

    let idp = (act_base + ab.ids) as *mut i32;
    for (i, &id) in ids.iter().enumerate() {
        unsafe {
            *idp.add(i) = id as i32;
        }
    }
    write_negs((act_base + ab.mask) as *mut u8, t);
    unsafe {
        let op = (act_base + ab.ones) as *mut u16;
        for i in 0..d as usize {
            *op.add(i) = 0x3c00;
        }
    }

    let ids_desc = AiTensorDesc::from_user_buffer(
        UserVa::new((act_base + ab.ids) as u64),
        ByteSize::new((t * 4) as u64),
        AiDtype::I32,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        &[DimSize::new(t)],
        TensorFlags::new(0),
    );

    let mut g = GraphManager::new();
    let mut b = B {
        g: &mut g,
        last: None,
        t,
        d,
        hd,
        eps,
        x: view_act(act_base, ab.x, &[t, d]),
        y: view_act(act_base, ab.y, &[t, d]),
        emb: view_act(act_base, ab.emb, &[t, d]),
        l: view_act(act_base, ab.l, &[t, d]),
        cl: view_act(act_base, ab.cl, &[t, d]),
        rl: view_act(act_base, ab.rl, &[t, d]),
        q: view_act(act_base, ab.q, &[t, d]),
        k: view_act(act_base, ab.k, &[t, d]),
        vv: view_act(act_base, ab.v, &[t, d]),
        t1: view_act(act_base, ab.t1, &[t, d]),
        t2: view_act(act_base, ab.t2, &[t, d]),
        t3: view_act(act_base, ab.t3, &[t, d]),
        f: view_act(act_base, ab.f, &[t, d]),
        s: view_act(act_base, ab.s, &[h, t, t]),
        p: view_act(act_base, ab.p, &[h, t, t]),
        h1: view_act(act_base, ab.h1, &[t, ff]),
        h2: view_act(act_base, ab.h2, &[t, ff]),
        h3: view_act(act_base, ab.h3, &[t, ff]),
        h4: view_act(act_base, ab.h4, &[t, ff]),
        me: view_act(act_base, ab.me, &[t, 1]),
        me2: view_act(act_base, ab.me2, &[t, 1]),
        ones: view_act(act_base, ab.ones, &[d]),
        mask: view_act(act_base, ab.mask, &[1, t, t]),
    };

    let gattr = GatherAttr {
        axis: TensorAxis::new(0),
        ..Default::default()
    };
    let emb_d = b.emb;
    let gd = AiKernelDesc::new(
        &gattr,
        AiTargetHint::PREFER_A100,
        TensorCount::new(2),
        TensorCount::new(1),
        &[model.wte, ids_desc, emb_d],
    );
    b.node(gd);
    let wpe_v = view(&model.wpe, &[t, d]);
    let x0 = b.x;
    b.bin(KernelOp::ADD, emb_d, wpe_v, x0);
    let hdim = hd;
    for lw in &model.layers {
        let xd = b.x;
        let ld = b.l;
        b.ln(xd, lw.ln1_w, lw.ln1_b, ld);
        let qd = b.q;
        let kd = b.k;
        let vd = b.vv;
        b.matmul(ld, lw.wq, qd, mm_attr(t, d, d, 1, (d, 1, 0), (d, 1, 0), (d, 1, 0), true));
        b.matmul(ld, lw.wk, kd, mm_attr(t, d, d, 1, (d, 1, 0), (d, 1, 0), (d, 1, 0), true));
        b.matmul(ld, lw.wv, vd, mm_attr(t, d, d, 1, (d, 1, 0), (d, 1, 0), (d, 1, 0), true));
        let sd = b.s;
        b.matmul(qd, kd, sd, mm_attr(t, t, hdim, h, (d, 1, hdim), (d, 1, hdim), (t, 1, t * t), true));
        let md = b.mask;
        let pd = b.p;
        let sa = SoftmaxAttr {
            axis: TensorAxis::new(2),
            scale: 1.0,
            max_bias: 0.0,
            ..Default::default()
        };
        let sdesc = AiKernelDesc::new_with_op(
            KernelOp::SOFTMAX,
            &sa,
            AiTargetHint::PREFER_A100,
            TensorCount::new(2),
            TensorCount::new(1),
            &[sd, md, pd],
        );
        b.node(sdesc);
        let t1d = b.t1;
        b.matmul(pd, vd, t1d, mm_attr(t, hdim, t, h, (t, 1, t * t), (d, 1, hdim), (d, 1, hdim), false));
        let t2d = b.t2;
        b.matmul(t1d, lw.wo, t2d, mm_attr(t, d, d, 1, (d, 1, 0), (d, 1, 0), (d, 1, 0), true));
        let t3d = b.t3;
        b.bin(KernelOp::ADD, t2d, lw.bo, t3d);
        let yd = b.y;
        b.bin(KernelOp::ADD, xd, t3d, yd);
        b.ln(yd, lw.ln2_w, lw.ln2_b, ld);
        let h1d = b.h1;
        let h2d = b.h2;
        let h3d = b.h3;
        let h4d = b.h4;
        b.matmul(ld, lw.wfc, h1d, mm_attr(t, ff, d, 1, (d, 1, 0), (d, 1, 0), (ff, 1, 0), true));
        b.bin(KernelOp::ADD, h1d, lw.bfc, h2d);
        let ua = UnaryAttr {
            alpha: 1.702,
            beta: 0.0,
            ..Default::default()
        };
        b.unary(KernelOp::SCALE, &ua, h2d, h3d);
        b.unary(KernelOp::SIGMOID, &UnaryAttr::default(), h3d, h4d);
        b.bin(KernelOp::MUL, h2d, h4d, h1d);
        let t2d = b.t2;
        let t3d = b.t3;
        b.matmul(h1d, lw.wproj, t2d, mm_attr(t, d, ff, 1, (ff, 1, 0), (ff, 1, 0), (d, 1, 0), true));
        b.bin(KernelOp::ADD, t2d, lw.bproj, t3d);
        b.bin(KernelOp::ADD, yd, t3d, xd);
    }

    let xf = b.x;
    let fd = b.f;
    b.ln(xf, model.lnf_w, model.lnf_b, fd);
    let logits_desc = view_act(act_base, ab.logits, &[t, v]);
    b.matmul(fd, model.wte, logits_desc, mm_attr(t, v, d, 1, (d, 1, 0), (d, 1, 0), (v, 1, 0), true));

    let blob = g.freeze().expect("freeze failed");
    let entry = blob.submit_entry(UserToken::new(token));
    submit_graph(channel, &entry).expect("submit failed");
    wait_graph_complete(&entry, channel).expect("graph execution failed");

    let lp = (act_base + ab.logits) as *const u16;
    let base = ((t - 1) * v) as usize;
    let mut best = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for j in 0..v as usize {
        let val = f16_to_f32(unsafe { *lp.add(base + j) });
        if val > best_v {
            best_v = val;
            best = j as u32;
        }
    }
    best
}

fn view_act(base: usize, off: usize, shape: &[u32]) -> AiTensorDesc {
    let elems: usize = shape.iter().map(|&x| x as usize).product();
    let dims: Vec<DimSize> = shape.iter().map(|&x| DimSize::new(x)).collect();
    AiTensorDesc::from_user_buffer(
        UserVa::new((base + off) as u64),
        ByteSize::new((elems * 2) as u64),
        AiDtype::F16,
        AiTensorFormat::ANY,
        AiTensorLayout::DENSE,
        &dims,
        TensorFlags::new(0),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: k3_gpt <model.bin> <ids_csv> <n_gen>");
        std::process::exit(1);
    }
    let model_path = &args[1];
    let mut ids: Vec<u32> = args[2]
        .split(',')
        .map(|s| s.parse().expect("bad id"))
        .collect();
    let n_gen: usize = args[3].parse().expect("bad n_gen");

    pin_core(9);
    let tensor_mgr = TensorManager::new();
    let file = std::fs::read(model_path).expect("read model failed");
    let mut warena_t = tensor_mgr
        .alloc_tensor(AiDtype::U8, &[file.len() as u32])
        .expect("alloc weight arena failed");
    warena_t.as_mut_slice().copy_from_slice(&file);
    let wbase = warena_t.as_mut_slice().as_ptr() as usize;
    let model = load_model(&file, wbase + 36);

    let (ab, act_bytes) = ActBufs::new(TMAX, model.cfg.d, model.cfg.ff, model.cfg.h, model.cfg.v);
    let mut aarena_t = tensor_mgr
        .alloc_tensor(AiDtype::U8, &[act_bytes as u32])
        .expect("alloc act arena failed");
    let act_base = aarena_t.as_mut_slice().as_ptr() as usize;

    let channel = build_channel().expect("failed to build /dev/k3_airunner channel");
    let mut token: u32 = 1;
    let t0 = std::time::Instant::now();
    for _ in 0..n_gen {
        let next = step(&channel, &model, &ab, act_base, &ids, token);
        token += 1;
        ids.push(next);
        println!("tok {}", next);
    }
    let dt = t0.elapsed();
    println!("gen {} tokens in {:?}", n_gen, dt);
    println!("ids: {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    let _ = &mut aarena_t;
}
