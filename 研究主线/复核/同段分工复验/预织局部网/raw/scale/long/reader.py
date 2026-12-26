"""Isolated causal forward: one raw file per sample. No retrieval, instructions or graph."""
import os,sys,time,hashlib,json,math,gc
from pathlib import Path
def offline(event,arg):
    if event in ('socket.connect','socket.sendto','socket.getaddrinfo','socket.gethostbyname'):raise RuntimeError('offline')
sys.addaudithook(offline)
assert __debug__ and os.environ['HF_HUB_OFFLINE']=='1'
import torch,numpy as np,psutil,tokenizers
from safetensors import safe_open
import transformers
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.cuda.set_per_process_memory_fraction(0.565)
M=2**20
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,x):
    with p.open('x',encoding='utf8')as f:json.dump(x,f,ensure_ascii=False,allow_nan=False)
key,root,chunk=sys.argv[1:]
block_size=int(chunk)
assert key in ("qwen","dec") and block_size in (256,384)
pin=read(Path('model.json'))
path=Path(root)/pin['weight']
assert sha(path)==pin['expected_sha256'] and sha(path.parent/'config.json')==pin['config'] and sha(path.parent/'tokenizer.json')==pin['tokenizer']
cfg=read(path.parent/'config.json')
bloom=key=='bloom';qwen=key in ('qwen','dec')
if qwen:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
    Config,Block,Rotary,Norm=mod.Qwen3_5TextConfig,mod.Qwen3_5DecoderLayer,mod.Qwen3_5TextRotaryEmbedding,mod.Qwen3_5RMSNorm
elif bloom:
    from transformers.models.bloom import modeling_bloom as mod
    Config,Block=mod.BloomConfig,mod.BloomBlock
else:
    assert key=='smol'
    from transformers.models.llama import modeling_llama as mod
    Config,Block,Rotary,Norm=mod.LlamaConfig,mod.LlamaDecoderLayer,mod.LlamaRotaryEmbedding,mod.LlamaRMSNorm
config=Config.from_dict(cfg.get('text_config',cfg))
config._attn_implementation='eager'
prefix='model.language_model.' if qwen else '' if bloom else 'model.'
wordkey=prefix+('word_embeddings.weight'if bloom else 'embed_tokens.weight')
low=1e10
def meter():
    global low
    free=torch.cuda.mem_get_info()[0]/M
    low=min(low,free)
    if free<1536 or psutil.virtual_memory().available<1950*M:raise MemoryError((free,psutil.virtual_memory().available/M))
    return free
def load(m,sub):
    state={}
    with safe_open(str(path),framework='pt',device='cpu') as weights:
        for n in m.state_dict():state[n]=weights.get_tensor(prefix+sub+n).to('cuda',torch.float32)
    m.load_state_dict(state,strict=True,assign=True)
    return m.eval()
"""Layer-major streaming. No truncation of the attention or recurrent past."""
from types import SimpleNamespace
class Carry:
    def __init__(self,idx,n):
        self.idx=idx;self.n=n;self.end=0
        self.buffer=SimpleNamespace(conv_states=[None],recurrent_states=[None],record_past=False)
        self.layers={idx:self.buffer}
    def has_previous_state(self,i,state_idx=0):
        assert i==self.idx and state_idx==0
        return self.buffer.recurrent_states[0]is not None
    def update_conv_state(self,mix,i,conv_kernel_size):
        assert i==self.idx and conv_kernel_size>1
        prev=self.buffer.conv_states[0]
        joined=torch.cat((prev,mix),dim=-1) if prev is not None else mix
        self.buffer.conv_states[0]=joined[:,:,-(conv_kernel_size-1):].contiguous().clone()
        return joined
    def update_recurrent_state(self,t,i):
        assert i==self.idx and t is not None
        self.buffer.recurrent_states[0]=t
    def update(self,k,v,i,*args,**kwargs):
        assert i==self.idx and k.shape==v.shape and k.shape[0]==1 and self.end==block_start
        if self.end==0:
            shape=(1,k.shape[1],self.n,k.shape[-1])
            self.k=k.new_empty(shape);self.v=v.new_empty(shape)
        stop=self.end+k.shape[2]
        self.k[:,:,self.end:stop].copy_(k);self.v[:,:,self.end:stop].copy_(v)
        self.end=stop
        return self.k[:,:,:stop],self.v[:,:,:stop]
def store(name,t):
    x=t[0].detach().contiguous().cpu().numpy()
    if name not in memo:
        assert block_start==0
        memo[name]=np.empty((whole,)+x.shape[1:],dtype=x.dtype)
        offsets_filled[name]=0
    assert offsets_filled[name]==block_start
    memo[name][block_start:block_start+len(x)]=x
    offsets_filled[name]+=len(x)
def stream(layer,x,positions,pe):
    global block_start
    n=positions.shape[1];assert tuple(x.shape[:2])==(1,n)
    buf=Carry(level,n)
    out=torch.empty_like(x)
    block_start=0
    linear=config.layer_types[level]=='linear_attention'
    while block_start<n:
        a=block_start;b=min(n,a+block_size)
        if n-b==1:b-=64
        assert b==n or (b-a)%64==0
        if linear:att=None
        else:
            att=torch.full((1,1,b-a,b),torch.finfo(torch.float32).min,device='cuda').triu_(a+1)
        out[:,a:b]=layer(x[:,a:b],position_embeddings=tuple(t[:,a:b]for t in pe),attention_mask=att,position_ids=positions[:,a:b],past_key_values=buf)
        del att
        block_start=b
    assert linear and buf.has_previous_state(level) or not linear and buf.end==n
    block_start=0
    return out

def trace(*args,**kwargs):
    q,k=before(*args,**kwargs)
    if tag:
        store('q'+tag,q.transpose(1,2));store('k'+tag,k.transpose(1,2))
    return q,k
def bloom_hook(attach,inp,y):
    q,k,_=layers[level].self_attention._reshape(y)
    store('q'+tag,q.transpose(1,2));store('k'+tag,k.transpose(1,2))
def project(x,ids):
    n=len(x)
    best=[];logz=[];maxlogit=[];real=[];rank=[]
    for i in range(0,n,64):
        end=min(i+64,n)
        z=torch.nn.functional.linear(x[i:end],emb)
        v,j=z.max(1);center=z-v[:,None]
        # Stable accumulation. Only token lookup uses the following ID.
        den=center.exp().sum(1,dtype=torch.float64)
        logz.append(v.double()+den.log());best.append(j);maxlogit.append(v)
        stop=min(end,n-1)
        if i<stop:
            target=z[:stop-i].gather(1,ids[i+1:stop+1,None])
            real.append(target.flatten());rank.append(1+(z[:stop-i]>target).sum(1))
        del z,center
    out={name:torch.cat(a).cpu().numpy()for name,a in [('best',best),('logz',logz),('maxlogit',maxlogit),('true_logit',real),('rank',rank)]}
    out['logp']=out['true_logit']-out['logz'][:-1]
    assert np.isfinite(out['logp']).all()and np.max(out['logp'])<=1e-7
    return {k:v.tolist()for k,v in out.items()}
@torch.inference_mode()
def run(file):
    global memo,tag,level,block_start,whole,offsets_filled
    block_start=0;offsets_filled={}
    tick=time.perf_counter()
    raw=file.read_bytes().decode('utf8')
    assert sha(file)==file.stem
    encoded=tk.encode(raw,add_special_tokens=False)
    n=len(encoded.ids)
    assert 1<n<=16384
    whole=n
    ids=torch.tensor(encoded.ids,device='cuda')
    x=emb[ids][None]
    if bloom:x=pre(x)
    memo={}
    store('h0',x)
    positions=torch.arange(n,device='cuda')[None]
    mask=None
    if bloom:alibi=mod.build_alibi_tensor(torch.ones((1,n),device='cuda'),config.n_head,torch.float32)
    else:pe=rotary(x,positions[None].expand(3,-1,-1) if qwen else positions)
    for level,layer in enumerate(layers):
        tag='12'if level==11 else 'end'if level==len(layers)-1 else ''
        if bloom:x=layer(x,alibi=alibi,attention_mask=mask)[0]
        else:
            linear=qwen and config.layer_types[level]=='linear_attention'
            x=stream(layer,x,positions,pe)
        if tag:store('h'+tag,x)
        if level%8==7:meter()
    last=norm(x)
    store('norm',last)
    assert all(v==n for v in offsets_filled.values()) and len(memo)==8 and all(arr.shape[0]==n and np.isfinite(arr).all()for arr in memo.values())
    intermediate=time.perf_counter()
    out=project(last[0],ids);out.update(ids=encoded.ids,offsets=encoded.offsets)
    target=Path('out')/file.stem
    target.mkdir()
    with (target/'observations.npz').open('xb')as f:np.savez(f,**memo)
    put(target/'output.json',out)
    memo.clear()
    free=meter()
    put(target/'receipt.json',dict(size=n,chunk=block_size,sha=file.stem,model=key,weight=pin['expected_sha256'],version=transformers.__version__,
             module=sha(Path(mod.__file__)),torch=torch.__version__,layers=len(layers),forward=intermediate-tick,
             seconds=time.perf_counter()-tick,low=low,allocated=torch.cuda.max_memory_allocated()/M,
             reserved=torch.cuda.max_memory_reserved()/M,peak=psutil.Process().memory_info().peak_wset/M,
             files={p.name:sha(p)for p in target.iterdir()}))
    print('ok',file.stem[:10],n,round(time.perf_counter()-tick,3),int(free),int(low),flush=True)
    del x,last,mask
with torch.inference_mode():
    print('CUDA',torch.cuda.get_device_name(0),'free',meter(),flush=True)
    assert meter()>4850
    emb=torch.empty((config.vocab_size,config.hidden_size),device='cuda',dtype=torch.float32)
    for start in range(0,len(emb),8192):
        with safe_open(str(path),framework='pt',device='cpu')as st:
            assert not any(s.endswith('lm_head.weight')for s in st.keys())
            emb[start:start+8192].copy_(st.get_slice(wordkey)[start:start+8192])
    if bloom:
        pre=load(torch.nn.LayerNorm(config.hidden_size,eps=config.layer_norm_epsilon),'word_embeddings_layernorm.')
        norm=load(torch.nn.LayerNorm(config.hidden_size,eps=config.layer_norm_epsilon),'ln_f.')
    else:
        rotary=Rotary(config).to('cuda')
        norm=load(Norm(config.hidden_size,eps=config.rms_norm_eps),'norm.')
        before=mod.apply_rotary_pos_emb
        mod.apply_rotary_pos_emb=trace
    layers=[]
    for j in range(config.num_hidden_layers):
        with torch.device('meta'):layer=Block(config,j)
        layers.append(load(layer,('h.'if bloom else 'layers.')+str(j)+'.'))
        if bloom and j in [11,config.num_hidden_layers-1]:layer.self_attention.query_key_value.register_forward_hook(bloom_hook)
        meter()
    tk=tokenizers.Tokenizer.from_file(str(path.parent/'tokenizer.json'));tk.no_padding();tk.no_truncation()
    print('ready',key,round(meter()),round(torch.cuda.memory_allocated()/M),flush=True)
    for file in sorted(Path('text').glob('*.txt')):run(file)
