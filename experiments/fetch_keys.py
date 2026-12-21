from pathlib import Path
import json, hashlib, urllib.request, struct, time
BASE='https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/0b86787a3396095bc19ab2746ac58040ee53cc01/'
CACHE=Path('parts')
def get(name,start=None,size=None):
    for delay in (1,3,7,10):
        try:
            q=urllib.request.Request(BASE+name)
            if start is not None:q.add_header("Range",f"bytes={start}-{start+size-1}")
            with urllib.request.urlopen(q,timeout=60) as resp:
                if start is not None:
                    assert resp.status==206 and resp.headers['Content-Range'].startswith(f'bytes {start}-{start+size-1}/')
                raw=resp.read(size or 8000000)
                if size is not None:assert len(raw)==size
                return raw
        except Exception as e:
            print(type(e).__name__,name,flush=True)
            time.sleep(delay)
    raise RuntimeError(name)
LAYERS=list(range(3,40,4))
def prepare():
    CACHE.mkdir(exist_ok=True)
    records={}
    locations=json.loads(get('model.safetensors.index.json'))['weight_map']
    headers={}
    for i in LAYERS:
        k=f'model.language_model.layers.{i}.self_attn.k_proj.weight'
        name=locations[k]
        if name not in headers:
            h=get(name,0,262144)
            n=struct.unpack_from('<Q',h)[0]+8
            if n>len(h):h=get(name,0,n)
            headers[name]=(n,json.loads(h[8:n]))
        offset,index=headers[name]
        entry=index[k]
        assert entry['dtype']=='BF16' and entry['shape']==[512,2048]
        start,end=entry['data_offsets']
        assert end-start==2*512*2048
        target=CACHE/f'k{i}.bf16'
        if not target.exists():
            buf=get(name,offset+start,end-start)
            with target.open('xb') as f:f.write(buf)
        buf=target.read_bytes()
        assert len(buf)==end-start
        records[k]=dict(file=name,offset=offset+start,length=len(buf),sha256=hashlib.sha256(buf).hexdigest())
        if i==39:assert records[k]['sha256']=='4c8de8b40238189283645b0a510c1b523f4b2e04b3c4dda3d757b9abe14c7263'
        print(i,len(buf),flush=True)
    (CACHE/'index.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':prepare()
