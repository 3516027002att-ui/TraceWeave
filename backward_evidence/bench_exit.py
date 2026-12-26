"""Time real layer truncation on GPU. Includes model, sentence gathers, linear readout.
Timer excludes tokenization, host transfer, parser and graph traversal. All at batch 16.
"""
import gc
import json
import time
import numpy as np
from features import OUT, CACHE, encode, load, tokenizer, collate, torch, transformers
from measure import Dataset
from worlds import generate

@torch.inference_mode()
def benchmark(a,cuts,bs=16):
    ds=Dataset([r for r in generate() if r.split=='both'])
    enc=encode(tokenizer(a),a,ds.rows)
    b=[collate(enc,list(range(i,i+bs)),ds.M) for i in range(0,len(ds.rows),bs)]
    print(a,len(ds.rows),'batch',bs,'max lengths',[x[0].shape[1] for x in b],flush=True)
    model,mods=load(a)
    del mods
    output={}
    for cut in cuts:
        if a=='dec':
            model.layers=model.layers[:cut]
        else:
            model.encoder.layer=model.encoder.layer[:cut]
        gc.collect()
        torch.cuda.empty_cache()
        pre=np.load(CACHE/f'{a}_{cut}.npz')
        w=torch.tensor(pre['w'],device='cuda')
        bias=torch.tensor(pre['b'],dtype=torch.float32,device='cuda')
        reference=pre['scores'][[r.split=='both' for r in generate()],:ds.M]
        pre.close()
        ar=torch.arange(bs,device='cuda')[:,None]
        def predict(batch):
            x,mask,p=batch
            h=model(input_ids=x,attention_mask=mask).last_hidden_state
            return h[ar,p[:,:-2]].float()@w+bias
        for q in b[:5]:predict(q)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        scores=[]
        for i,q in enumerate(b):
            torch.cuda.synchronize()
            t=time.perf_counter()
            s=predict(q)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1e3)
            scores.append(s.cpu().numpy())
        sizes=[q[0].shape[1] for q in b]
        new=np.concatenate(scores)
        picks,aux=ds.execute(new,True)
        orig,aux0=ds.execute(reference,True)
        result={'params_backbone':sum(p.numel() for p in model.parameters()),
           'params_head':w.numel()+1,'peak_live_mib':torch.cuda.max_memory_allocated()/1048576,
           'batch':bs,'batches':len(times),'median_batch_ms':float(np.median(times)),
           'p90_batch_ms':float(np.quantile(times,.9)),'mean_batch_ms':float(np.mean(times)),
           'mean_padded_length':float(np.mean(sizes)),'rows_per_second':len(ds.rows)*1000./sum(times),
           'chain':float((picks==ds.y).all(1).mean()),'graph':float(aux['graph'].mean()),
           'saved_full_chain_agreement':float((orig==picks).all(1).mean()),
           'max_score_delta':float(np.max(np.abs(new-reference))),
           'times_ms':[round(z,4) for z in times]}
        output[str(cut)]=result
        print(a,cut,{k:round(z,4) for k,z in result.items() if k!='times_ms'},flush=True)
    return output
if __name__=='__main__':
    transformers.logging.set_verbosity_error()
    torch.set_num_threads(3)
    results={'gpu':torch.cuda.get_device_name(),'batch':16,'split':'both','warmup':5,
             'timed':'resident GPU, encoder, sentence gather and affine readout, synchronized wall time'}
    for a,cuts in [('tiny',[2,1]),('mac',[12,6,3]),('dec',[24,8,4])]:
        results[a]=benchmark(a,cuts)
        gc.collect()
        torch.cuda.empty_cache()
        (OUT/'exit_benchmark.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')
