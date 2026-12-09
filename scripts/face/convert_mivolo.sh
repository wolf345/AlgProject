#!/usr/bin/env bash
# MiVOLO v2（mivolo_d1_384，6 通道人脸+人体）-> ncnn
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/face/intermediate/mivolo"
PY="${PY:-python3}"
PNNX="${PNNX:-pnnx}"
mkdir -p "$WORK"

if [[ ! -f "$WORK/MiVOLO/mivolo/model/mivolo_model.py" ]]; then
    git clone --depth 1 https://github.com/WildChlamydia/MiVOLO.git "$WORK/MiVOLO"
fi

WEIGHT="$WORK/model.safetensors"
if [[ ! -f "$WEIGHT" ]]; then
    echo "下载 MiVOLO v2 权重"
    curl -fL --retry 3 --connect-timeout 20 -o "$WEIGHT" \
        "https://hf-mirror.com/iitolstykh/mivolo_v2/resolve/main/model.safetensors"
fi

# 新版 timm 的 VOLO.__init__ 多了 pos_drop_rate，上游还是按位置传参，这里改成按名字传。
MODEL_PY="$WORK/MiVOLO/mivolo/model/mivolo_model.py"
"$PY" - <<PY
from pathlib import Path
path = Path("${MODEL_PY}")
text = path.read_text()
old = """        super().__init__(
            layers,
            img_size,
            in_chans,
            num_classes,
            global_pool,
            patch_size,
            stem_hidden_dim,
            embed_dims,
            num_heads,
            downsamples,
            outlook_attention,
            mlp_ratio,
            qkv_bias,
            drop_rate,
            attn_drop_rate,
            drop_path_rate,
            norm_layer,
            post_layers,
            use_aux_head,
            use_mix_token,
            pooling_scale,
        )"""
new = """        super().__init__(
            layers=layers,
            img_size=img_size,
            in_chans=in_chans,
            num_classes=num_classes,
            global_pool=global_pool,
            patch_size=patch_size,
            stem_hidden_dim=stem_hidden_dim,
            embed_dims=embed_dims,
            num_heads=num_heads,
            downsamples=downsamples,
            outlook_attention=outlook_attention,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            post_layers=post_layers,
            use_aux_head=use_aux_head,
            use_mix_token=use_mix_token,
            pooling_scale=pooling_scale,
        )"""
if old in text:
    path.write_text(text.replace(old, new, 1))
    print("patched mivolo_model.py")
elif "layers=layers" in text:
    print("mivolo_model.py already patched")
else:
    raise SystemExit("mivolo_model.py 的 super().__init__ 对不上，无法打补丁")
PY

"$PY" - <<PY
import math
import sys
sys.path.insert(0, "${WORK}/MiVOLO")
import torch
import torch.nn.functional as F
import timm
from timm.layers.bottleneck_attn import PosEmbedRel
from timm.models.volo import OutlookAttention
import mivolo.model.mivolo_model  # noqa: F401
from safetensors.torch import load_file

model = timm.create_model("mivolo_d1_384", pretrained=False, num_classes=3, in_chans=6, img_size=384)
model.eval()
state = load_file("${WEIGHT}")
stripped = {}
prefix = "mivolo.model."
for key, value in state.items():
    stripped[key[len(prefix):] if key.startswith(prefix) else key] = value
missing, unexpected = model.load_state_dict(stripped, strict=False)
print("missing", len(missing), "unexpected", len(unexpected))
if missing:
    print("missing sample", missing[:8])
    raise SystemExit("权重没有对上 mivolo_d1_384")

torch.manual_seed(0)
dummy = torch.randn(1, 6, 384, 384)
shapes = {}
hooks = []

def remember(mod, inp, out):
    x = inp[0]
    shapes[id(mod)] = (int(x.shape[1]), int(x.shape[2]))

for mod in model.modules():
    if isinstance(mod, OutlookAttention):
        hooks.append(mod.register_forward_hook(remember))
aux_tokens = {}

def remember_aux(mod, inp, out):
    aux_tokens["n"] = int(out.shape[1])

hooks.append(model.aux_head.register_forward_hook(remember_aux))
with torch.no_grad():
    reference = model(dummy)
for hook in hooks:
    hook.remove()
print("outlook", len(shapes), "aux tokens", aux_tokens["n"])

def unfold_weight(channels, kernel):
    weight = torch.zeros(channels * kernel * kernel, 1, kernel, kernel)
    for ch in range(channels):
        for i in range(kernel):
            for j in range(kernel):
                weight[ch * kernel * kernel + i * kernel + j, 0, i, j] = 1
    return weight

def bind(module, hw):
    height, width = hw
    channels = int(module.v.in_features)
    module.register_buffer("unfold_w", unfold_weight(channels, module.kernel_size))

    def forward(self, x):
        b = x.shape[0]
        c = int(self.v.in_features)
        k = self.kernel_size
        k2 = k * k
        heads = self.num_heads
        head_dim = c // heads
        h = math.ceil(height / self.stride)
        w = math.ceil(width / self.stride)
        spatial = h * w
        # 分组卷积等价于 Unfold，反卷积等价于 Fold。避开 Col2Im 和 5 维 permute。
        v = self.v(x).permute(0, 3, 1, 2)
        v = F.conv2d(v, self.unfold_w, stride=self.stride, padding=self.padding, groups=c)
        v = v.reshape(b * heads, head_dim * k2, spatial).permute(0, 2, 1)
        v = v.reshape(b * heads * spatial, head_dim, k2).permute(0, 2, 1)

        attn = self.pool(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        attn = self.attn(attn).reshape(b, spatial, heads, k2 * k2).permute(0, 2, 1, 3)
        attn = attn.reshape(b * heads * spatial, k2, k2)
        attn = attn * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        y = attn.matmul(v)
        y = y.reshape(b * heads, spatial, k2, head_dim).permute(0, 3, 2, 1)
        y = y.reshape(b, c * k2, h, w)
        op_h = height - ((h - 1) * self.stride - 2 * self.padding + k)
        op_w = width - ((w - 1) * self.stride - 2 * self.padding + k)
        y = F.conv_transpose2d(
            y, self.unfold_w, stride=self.stride, padding=self.padding,
            output_padding=(op_h, op_w), groups=c,
        )
        y = self.proj(y.permute(0, 2, 3, 1))
        return self.proj_drop(y)

    module.forward = forward.__get__(module, OutlookAttention)

for mod in model.modules():
    if isinstance(mod, OutlookAttention):
        bind(mod, shapes[id(mod)])

def relative_logits(q_bhwc, rel_k):
    b, h, w, _ = q_bhwc.shape
    x = q_bhwc.reshape(b * h, w, -1) @ rel_k.transpose(0, 1)
    x_pad = F.pad(x, [0, 1]).flatten(1)
    x_pad = F.pad(x_pad, [0, w - 1])
    x_pad = x_pad.reshape(b * h, w + 1, 2 * w - 1)
    return x_pad[:, :w, w - 1:].reshape(b, h, w, w)

def pos_forward(self, q):
    # 相对位置原本是 5 维 expand，ncnn 的 Tile 做不了。这里摊成 4 维 repeat。
    b = q.shape[0]
    height, width = self.height, self.width
    q_sp = q.reshape(b, height, width, -1)
    rel_w = relative_logits(q_sp, self.width_rel).reshape(b, height * width, width).repeat(1, 1, height)
    rel_h = relative_logits(q_sp.transpose(1, 2), self.height_rel)
    rel_h = rel_h.permute(0, 2, 1, 3).reshape(b, height * width, height, 1).repeat(1, 1, 1, width)
    return rel_h.reshape(b, height * width, height * width) + rel_w

PosEmbedRel.forward = pos_forward

tokens = aux_tokens["n"]

def forward_head(self, x, pre_logits=False, targets=None, epoch=None):
    if self.global_pool == "avg":
        pooled = x.mean(dim=1)
    elif self.global_pool == "token":
        pooled = x[:, 0]
    else:
        pooled = x
    if pre_logits:
        return pooled
    out = self.head(pooled)
    if self.aux_head is not None:
        aux = self.aux_head(x[:, 1:])
        aux = aux.permute(0, 2, 1).unsqueeze(-1)
        aux = F.max_pool2d(aux, kernel_size=(tokens, 1))
        out = out + 0.5 * aux.reshape(out.shape[0], -1)
    return out

model.forward_head = forward_head.__get__(model, type(model))
with torch.no_grad():
    rewritten = model(dummy)
delta = float((rewritten - reference).abs().max())
print("rewrite maxabs", delta)
if delta > 1e-4:
    raise SystemExit("改写后的 MiVOLO 与原模型不一致")

torch.onnx.export(
    model, dummy, "${WORK}/mivolo-v2-d1-384.onnx",
    input_names=["input"], output_names=["output"],
    opset_version=18, dynamo=False,
)
print("onnx ok")
PY

(
    cd "$WORK"
    "$PNNX" mivolo-v2-d1-384.onnx "inputshape=[1,6,384,384]" "fp16=0" "optlevel=2"
)

# 当前 ncnn 没有 SDPA，拆成 MatMul + 缩放 + Softmax + MatMul。
"$PY" - <<PY
import math
from pathlib import Path
path = Path("${WORK}/mivolo_v2_d1_384.ncnn.param")
lines = path.read_text().splitlines()
out = [lines[0]]
body = []
for line in lines[2:]:
    parts = line.split()
    if not parts or parts[0] != "SDPA":
        body.append(line)
        continue
    name = parts[1]
    bottoms = parts[4:7]
    top = parts[7]
    prev = None
    for older in reversed(body):
        if older.split()[0] == "Reshape":
            prev = older
            break
    head_dim = None
    for item in prev.split():
        if item.startswith("0="):
            head_dim = int(item.split("=", 1)[1])
            break
    if head_dim is None or head_dim <= 0:
        raise SystemExit(f"找不到 {name} 的 head dim")
    scale = float(f"{1.0 / math.sqrt(head_dim):.8g}")
    q, k, v = bottoms
    qk, scaled, prob = f"{name}_qk", f"{name}_scaled", f"{name}_prob"
    body.append(f"MatMul                   {name}_qk                2 1 {q} {k} {qk} 0=1")
    body.append(f"BinaryOp                 {name}_scale             1 1 {qk} {scaled} 0=2 1=1 2={scale}")
    body.append(f"Softmax                  {name}_softmax           1 1 {scaled} {prob} 0=2 1=1")
    body.append(f"MatMul                   {name}_av                2 1 {prob} {v} {top} 0=0")

blobs = set()
for line in body:
    parts = line.split()
    bottom_count = int(parts[2])
    top_count = int(parts[3])
    blobs.update(parts[4:4 + bottom_count + top_count])
out.append(f"{len(body)} {len(blobs)}")
out.extend(body)
path.write_text("\n".join(out) + "\n")
print("expanded SDPA, layers", len(body), "blobs", len(blobs))
PY

# pnnx 把相对位置的 repeat 留成了 torch.tile，改成按最后一维重复的 Tile。
"$PY" - <<PY
from pathlib import Path
path = Path("${WORK}/mivolo_v2_d1_384.ncnn.param")
lines = path.read_text().splitlines()

def reshape_whc(line):
    values = {}
    for item in line.split():
        if item.startswith("-") or "=" not in item:
            continue
        key, value = item.split("=", 1)
        if key.isdigit():
            values[key] = int(float(value))
    return values.get("0"), values.get("1"), values.get("2")

body = []
rows = lines[2:]
index = 0
while index < len(rows):
    parts = rows[index].split()
    nxt = rows[index + 1].split() if index + 1 < len(rows) else []
    if parts and parts[0] == "Tile" and nxt and nxt[0] == "torch.tile":
        width, height, channels = reshape_whc(body[-1])
        repeat = (height // width) if channels is None else (channels // height)
        if repeat < 1:
            raise SystemExit(f"无法确定 {parts[1]} 的重复次数")
        # 2 维只重复 w，避免 Tile 升成 c=1 的 3 维，后面的 Add 对不上。
        repeats = f"2,1,{repeat}" if channels is None else f"3,1,1,{repeat}"
        body.append(
            f"Tile                     {parts[1]:<24} 1 1 {parts[4]} {nxt[5]} -23302={repeats}"
        )
        index += 2
        continue
    body.append(rows[index])
    index += 1

if any(line.split()[0] == "torch.tile" for line in body if line.strip()):
    raise SystemExit("还有没改掉的 torch.tile")

# 当前 ncnn 的 InnerProduct 只把 2 维输入按行做线性变换。相对位置被收成了 3 维。
fixed = []
for index, line in enumerate(body):
    parts = line.split()
    nxt = body[index + 1].split() if index + 1 < len(body) else []
    if parts and parts[0] == "Reshape" and nxt and nxt[0] == "InnerProduct":
        width, height, channels = reshape_whc(line)
        if channels not in (None, -233) and width and height:
            line = line.replace(f"0={width} 1={height} 2={channels}", f"0={width} 1={height * channels}")
    fixed.append(line)
body = fixed

# CrossBottleneck 的 LayerNorm 统计量覆盖整个 C,H,W。ncnn 在 3 维上会按通道分开算，先拉成一维。
flattened = []
for line in body:
    parts = line.split()
    if parts and parts[0] == "LayerNorm" and "0=884736" in parts:
        bottom, top = parts[4], parts[5]
        flat, normed = f"{parts[1]}_flat", f"{parts[1]}_normed"
        flattened.append(f"Reshape                  {parts[1]}_in             1 1 {bottom} {flat} 0=884736")
        flattened.append(
            f"LayerNorm                {parts[1]:<24} 1 1 {flat} {normed} 0=884736 1=1.000000e-5 2=1"
        )
        flattened.append(f"Reshape                  {parts[1]}_out            1 1 {normed} {top} 0=48 1=48 2=384")
        continue
    flattened.append(line)
body = flattened

blobs = set()
for line in body:
    parts = line.split()
    bottom_count = int(parts[2])
    top_count = int(parts[3])
    blobs.update(parts[4:4 + bottom_count + top_count])
path.write_text(lines[0] + "\n" + f"{len(body)} {len(blobs)}\n" + "\n".join(body) + "\n")
print("rewrote tile, layers", len(body), "blobs", len(blobs))
PY

cp -f "$WORK/mivolo_v2_d1_384.ncnn.param" "$ROOT/models/face/mivolo-v2-d1-384-opt.param"
cp -f "$WORK/mivolo_v2_d1_384.ncnn.bin" "$ROOT/models/face/mivolo-v2-d1-384-opt.bin"
ls -lh "$ROOT/models/face/mivolo-v2-d1-384-opt."*
