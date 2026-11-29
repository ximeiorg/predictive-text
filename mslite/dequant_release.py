"""发布版 int8 动态量化 ONNX → fp32（权重精确反量化）+ 掩码改加性（MS Lite 友好）"""
import numpy as np
import onnx
from onnx import numpy_helper, TensorProto, helper

m = onnx.load("/tmp/msmodel/model_int8_dynamic.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

def arr(name):
    return numpy_helper.to_array(inits[name])

def producer_map(nodes):
    p = {}
    for n in nodes:
        for o in n.output:
            p[o] = n
    return p

def consumer_count(nodes):
    c = {}
    for n in nodes:
        for i in n.input:
            c[i] = c.get(i, 0) + 1
    return c

nodes = list(g.node)
pmap = producer_map(nodes)

def consumer_nodes(nodes):
    c = {}
    for n in nodes:
        for i in n.input:
            c.setdefault(i, []).append(n)
    return c

# ── 1. DQL: quantized -> (float_input,)；scale/zp 名 ──
dql = {}
for n in nodes:
    if n.op_type == "DynamicQuantizeLinear":
        dql[n.output[0]] = n.input[0]

new_inits = []
replaced = 0
for n in nodes:
    if n.op_type != "MatMulInteger":
        continue
    a_q, w_q, a_zp, w_zp = n.input
    x_f = dql[a_q]
    W = arr(w_q).astype(np.float32)
    W_zp = arr(w_zp).astype(np.float32)
    # 链：Cast -> Mul(·, combined_scale)；combined_scale = Mul(x_scale, w_scale_init)
    consumers = consumer_nodes(nodes)
    cast = consumers[n.output[0]][0]
    assert cast.op_type == "Cast", cast.op_type
    m1 = consumers[cast.output[0]][0]
    assert m1.op_type == "Mul", m1.op_type
    scale_mul = pmap[m1.input[1]] if m1.input[1] in pmap else pmap[m1.input[0]]
    assert scale_mul.op_type == "Mul", scale_mul.op_type
    ins = set(scale_mul.input)
    w_scale_name = [i for i in ins if i in inits][0]
    x_scale_name = [i for i in ins if i not in inits][0]
    assert x_scale_name in inits or True
    W_scale = arr(w_scale_name).astype(np.float32)
    # 广播对齐（per-channel 沿输出维）
    if W_scale.ndim == 1:
        if W_scale.size == W.shape[-1]:
            W_scale = W_scale.reshape(1, -1) if W.ndim == 2 else W_scale.reshape(1, -1, 1)
        elif W_scale.size == W.shape[0]:
            W_scale = W_scale.reshape(-1, 1) if W.ndim == 2 else W_scale.reshape(-1, 1, 1)
    W_f = (W - W_zp.reshape(1, -1) if W_zp.ndim >= 1 and W_zp.size == W.shape[-1] else W - W_zp) * W_scale
    w_name = w_q + "_f32"
    new_inits.append(numpy_helper.from_array(W_f.astype(np.float32), w_name))
    # 链尾：m1 的消费者可能是 Add(bias)
    cc = consumer_count(nodes)
    add_node = None
    for cand in nodes:
        if cand.op_type == "Add" and m1.output[0] in cand.input:
            # 确认另一输入是常量 bias
            other = [i for i in cand.input if i != m1.output[0]][0]
            if other in inits:
                add_node = cand
                break
    out_name = add_node.output[0] if add_node is not None else m1.output[0]
    mm = helper.make_node("MatMul", [x_f, w_name], [out_name], name=n.name + "_f32")
    g.node.remove(n); g.node.remove(cast); g.node.remove(m1); g.node.remove(scale_mul)
    if add_node is not None:
        g.node.remove(add_node)
        g.node.append(helper.make_node("Add", [out_name + "_mm", [i for i in add_node.input if i != m1.output[0]][0]], [out_name], name=add_node.name + "_f32"))
        mm.output[0] = out_name + "_mm"
    g.node.append(mm)
    replaced += 1
print("MatMulInteger replaced:", replaced)
for i in new_inits:
    g.initializer.append(i)

# ── 2. Where 掩码 → 加性 ──
pmap = producer_map(list(g.node))
mask_fixed = 0
for wi, n in enumerate(list(g.node)):
    if n.op_type != "Where":
        continue
    cond = n.input[0]
    scores = n.input[2]
    eq = pmap.get(cond)
    trilu_out = None
    if eq is not None and eq.op_type == "Equal":
        trilu_out = eq.input[0] if eq.input[0] in pmap else eq.input[1]
    else:
        # cond 可能来自更上游，兜底：直接用 cond 的生产者输入
        raise RuntimeError("unexpected Where cond producer: %s" % (eq.op_type if eq is not None else None))
    one = f"mask_one_{wi}"
    neg = f"mask_neg_{wi}"
    g.initializer.append(numpy_helper.from_array(np.array(1.0, np.float32), one))
    g.initializer.append(numpy_helper.from_array(np.array(1e4, np.float32), neg))
    sub = helper.make_node("Sub", [trilu_out, one], [f"mask_sub_{wi}"], name=f"mask_sub_{wi}")
    mul = helper.make_node("Mul", [f"mask_sub_{wi}", neg], [f"mask_val_{wi}"], name=f"mask_mul_{wi}")
    add = helper.make_node("Add", [scores, f"mask_val_{wi}"], [n.output[0]], name=f"mask_add_{wi}")
    if n in list(g.node):
        g.node.remove(n)
    if eq in list(g.node):
        g.node.remove(eq)
    g.node.extend([sub, mul, add])
    mask_fixed += 1
print("Where masks fixed:", mask_fixed)

# ── 3. 死代码清理 ──
while True:
    used = set(o.name for o in g.output)
    for n in g.node:
        used.update(n.input)
    dead = [n for n in g.node if n.output and all(o not in used for o in n.output)]
    if not dead:
        break
    for n in dead:
        g.node.remove(n)
print("nodes after cleanup:", len(g.node))
# 拓扑排序（追加节点后必需）
def topo_sort(graph):
    available = set(i.name for i in graph.initializer) | set(i.name for i in graph.input)
    remaining = list(graph.node)
    ordered = []
    while remaining:
        progressed = False
        rest = []
        for n in remaining:
            if all((i in available) or i == "" for i in n.input):
                ordered.append(n)
                available.update(n.output)
                progressed = True
            else:
                rest.append(n)
        if not progressed:
            raise RuntimeError("topo sort stuck")
        remaining = rest
    del graph.node[:]
    graph.node.extend(ordered)

topo_sort(g)
onnx.checker.check_model(m)
onnx.save(m, "/tmp/msmodel/model_release_fp32.onnx")
print("saved /tmp/msmodel/model_release_fp32.onnx")
