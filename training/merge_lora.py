"""Fold a PEFT LoRA adapter into a Hugging Face safetensors checkpoint: W += (alpha / r) * B @ A.
Usage: merge_lora.py BASE_DIR ADAPTER_DIR OUT_DIR"""
import json, shutil, sys, glob, os
import mlx.core as mx

base, adapter, out = sys.argv[1:4]
cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]
lora = mx.load(os.path.join(adapter, "adapter_model.safetensors"))
pairs = {}
for k, v in lora.items():
    name = k.removeprefix("base_model.model.")
    stem, ab = name.rsplit(".lora_", 1)
    pairs.setdefault(stem + ".weight", {})[ab.split(".")[0]] = v
print(f"{len(pairs)} weights to update, scale {scale}")

os.makedirs(out, exist_ok=True)
for f in os.listdir(base):
    if not f.endswith(".safetensors") and os.path.isfile(os.path.join(base, f)):
        shutil.copy(os.path.join(base, f), os.path.join(out, f))
done = 0
for shard in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
    w = mx.load(shard)
    for name in list(w):
        if name in pairs:
            A, B = pairs[name]["A"].astype(mx.float32), pairs[name]["B"].astype(mx.float32)
            assert (B.shape[0], A.shape[1]) == tuple(w[name].shape), (name, A.shape, B.shape, w[name].shape)
            w[name] = (w[name].astype(mx.float32) + scale * (B @ A)).astype(w[name].dtype)
            done += 1
    mx.eval(w)
    mx.save_safetensors(os.path.join(out, os.path.basename(shard)), w, metadata={"format": "pt"})
    print("wrote", os.path.basename(shard))
assert done == len(pairs), f"only {done} of {len(pairs)} weights found in the base model"
print(f"merged {done} weights into {out}")
