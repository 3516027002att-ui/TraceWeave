"""Only cached IDs are passed to native transformers modules."""
from pathlib import Path
import os,sys,hashlib,json,time,datetime as dt,zipfile,gc

def block_network(event,args):
    if event in {"socket.connect","socket.getaddrinfo","socket.gethostbyname","socket.sendto"}:
        raise RuntimeError("Offline run: socket blocked")
sys.addaudithook(block_network)
assert os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
ROOT=Path(__file__).resolve().parent
MODEL,PREFIX=sys.argv[1:]
N=32
SOURCES=("w19","w01")
assert MODEL in ("qwen","dec","bloom","smol","imports")
assert PREFIX.split("-")[0].isalnum() and PREFIX.endswith("-"+MODEL)
stamp=lambda:dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
load=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

import psutil
def progress(stage):
    print(stamp(),stage,"rss_mib",round(psutil.Process().memory_info().rss/2**20,2),flush=True)
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
progress("torch")
import safetensors,transformers
from safetensors import safe_open
if MODEL in ("qwen","dec","imports"):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
    Config,Block,Norm,Rotary=mod.Qwen3_5TextConfig,mod.Qwen3_5DecoderLayer,mod.Qwen3_5RMSNorm,mod.Qwen3_5TextRotaryEmbedding
    progress("qwen3_5")
if MODEL in ("bloom","imports"):
    from transformers.models.bloom import modeling_bloom as mod
    Config,Block=mod.BloomConfig,mod.BloomBlock
    progress("bloom")
if MODEL in ("smol","imports"):
    from transformers.models.llama import modeling_llama as mod
    Config,Block,Norm,Rotary=mod.LlamaConfig,mod.LlamaDecoderLayer,mod.LlamaRMSNorm,mod.LlamaRotaryEmbedding
    progress("llama")
if MODEL=="imports": sys.exit(0)

