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
def relative(x,y):
    x=x.double();y=y.double();dist=(x-y).abs()
    assert x.shape==y.shape and torch.isfinite(dist).all()
    return dict(shape=list(x.shape),max_abs=float(dist.max()),norm_ratio=float(dist.norm()/y.norm().clamp_min(1e-10)),
                largest_row_relative=float((dist.flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-10)).max()))

def partial_npz(p,name):
    with zipfile.ZipFile(p)as z,z.open(name+'.npy')as f:
        fmt=np.lib.format.read_magic(f)
        assert fmt==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert not fortran and dtype==np.float32 and shape[0]>=N
        data=f.read(int(N*np.prod(shape[1:]))*dtype.itemsize)
        return torch.from_numpy(np.frombuffer(data,dtype=dtype).copy().reshape(N,*shape[1:]))

@torch.no_grad()
def main():
    pin=load(ROOT.parent.parent/'seal.json')['pins']['models'][MODEL]
    root=(Path.home()/'.cache/huggingface/hub' if MODEL=='dec' else Path('D:/model/OpenO1'))/pin['snapshot']
    path=root/pin['weight']
    assert sha(path)==pin['expected_sha256'] and sha(root/'config.json')==pin['config']
    raw=load(root/'config.json');config=Config.from_dict(raw.get('text_config',raw))
    config._attn_implementation='eager'
    bloom=MODEL=='bloom';qwen=MODEL in ['qwen','dec']
    width=config.hidden_size;batch=len(SOURCES)
    names='model.language_model.' if qwen else '' if bloom else 'model.'
    tokenkey=names+('word_embeddings.weight'if bloom else 'embed_tokens.weight')
    src=[ROOT.parent/t/MODEL for t in SOURCES]
    records=[load(t/'output.json')for t in src]
    ids=torch.tensor([r['ids'][:N]for r in records],dtype=torch.long)
    results={t:dict(ids=ids[j].tolist(),source=sha(src[j]/'output.json'),states=sha(src[j]/'observations.npz'))for j,t in enumerate(SOURCES)}
    def compare(name,rows):
        for b,t in enumerate(SOURCES):
            target=partial_npz(src[b]/'observations.npz',name)
            results[t][name]=relative(rows[b],target)
    def loaded(module,sub):
        st={}
        with safe_open(str(path),framework='pt',device='cpu')as sf:
            for name in module.state_dict():
                # One materialized layer. Also detach the rare FP32 tensors from the file mapping.
                st[name]=sf.get_tensor(names+sub+name).to(torch.float32,copy=True)
        module.load_state_dict(st,strict=True,assign=True)
        return module.eval()
    def embed():
        with safe_open(str(path),framework='pt',device='cpu')as sf:
            matrix=sf.get_slice(tokenkey)
            assert matrix.get_shape()==[config.vocab_size,width] and not any(v.endswith('lm_head.weight') for v in sf.keys())
            return torch.stack([matrix[i:i+1].float()[0]for i in ids.flatten().tolist()]).view(batch,N,width)
    x=embed()
    if bloom:x=loaded(torch.nn.LayerNorm(width,eps=config.layer_norm_epsilon),'word_embeddings_layernorm.')(x)
    compare('h0',x)
    attmask=torch.full((batch,1,N,N),torch.finfo(torch.float32).min).triu(1)
    positions=torch.arange(N).expand(batch,-1)
    if not bloom:
        rotary=Rotary(config)
        pe=rotary(x,positions[None].expand(3,-1,-1) if qwen else positions)
        previous=mod.apply_rotary_pos_emb
        def trace(*args,**kwargs):
            q,k=previous(*args,**kwargs)
            if mark:
                compare('q'+mark,q.transpose(1,2));compare('k'+mark,k.transpose(1,2))
            return q,k
        mod.apply_rotary_pos_emb=trace
    else:alibi=mod.build_alibi_tensor(torch.ones((batch,N)),config.n_head,torch.float32)
    for index in range(config.num_hidden_layers):
        mark='12' if index==11 else 'end' if index==config.num_hidden_layers-1 else ''
        with torch.device('meta'): layer=Block(config,index)
        layer=loaded(layer,('h.'if bloom else 'layers.')+str(index)+'.')
        if bloom:
            if mark:
                def trace_bloom(module,inputs,mix):
                    q,k,_=layer.self_attention._reshape(mix)
                    compare('q'+mark,q.transpose(1,2));compare('k'+mark,k.transpose(1,2))
                hook=layer.self_attention.query_key_value.register_forward_hook(trace_bloom)
            x=layer(x,alibi=alibi,attention_mask=attmask)[0]
            if mark:hook.remove()
        else:
            linear=qwen and config.layer_types[index]=='linear_attention'
            x=layer(x,position_embeddings=pe,attention_mask=None if linear else attmask,position_ids=positions)
        if mark:compare('h'+mark,x)
        del layer
        if index%4==3:progress('block '+str(index+1))
    if bloom:last=loaded(torch.nn.LayerNorm(width,eps=config.layer_norm_epsilon),'ln_f.')(x)
    else:last=loaded(Norm(width,eps=config.rms_norm_eps),'norm.')(x)
    compare('norm',last)
    # Project selected positions against the full vocabulary, mapping a few rows at a time.
    sample=[0,6,14,22,30]
    logits=torch.empty(batch,len(sample),config.vocab_size)
    for i in range(0,config.vocab_size,2048):
        with safe_open(str(path),framework='pt',device='cpu')as sf:
            col=sf.get_slice(tokenkey)[i:i+2048].float()
            logits[:,:,i:i+2048]=torch.nn.functional.linear(last[:,sample],col)
        del col
    for b,t in enumerate(SOURCES):
        logits_b=logits[b].double()
        assert torch.isfinite(logits_b).all()
        for j,i in enumerate(sample):
            z=logits_b[j];v=z[ids[b,i+1]];o=records[b]
            item=dict(prefix_end=i,observed_next=int(ids[b,i+1]),best=int(z.argmax()),cache_best=o['best'][i],
                      rank=int((z>v).sum())+1,cache_rank=o['rank'][i],
                      logp=float(v-z.logsumexp(0)),cache_logp=o['logp'][i],maxlogit=float(z.max()),cache_max=o['maxlogit'][i])
            results[t].setdefault('predictions',[]).append(item)
        print(t,'relative',[(name,round(record['norm_ratio'],7))for name,record in results[t].items()if isinstance(record,dict)],
              'top1',sum(row['best']==row['cache_best']for row in results[t]['predictions']),
              'max |logp difference|',max(abs(row['logp']-row['cache_logp'])for row in results[t]['predictions']),flush=True)
    with (ROOT/(PREFIX+'.json')).open('x',encoding='utf8')as f:
        json.dump(dict(model=MODEL,pin=pin,transformers=transformers.__version__,torch=torch.__version__,module=sha(Path(mod.__file__)),
                 safetensors=safetensors.__version__,threads=torch.get_num_threads(),results=results),f,allow_nan=False,indent=1)
    progress('done')
main()

