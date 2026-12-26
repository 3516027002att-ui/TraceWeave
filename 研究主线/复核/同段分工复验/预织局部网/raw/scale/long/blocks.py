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
