"""Build a reversible K projection correction for a single pinned Qwen4 GGUF."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='2'
import hashlib, ctypes as ct, struct, json, time, sys
from pathlib import Path
import numpy as np
from fetch_keys import LAYERS,CACHE

MODEL=Path('Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf')
SHA='15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05'
OFFSETS=[16511138048,18627948032,20744758016,22791821312,24838884608,
         26955694592,29002757888,31049821184,33166631168,35435369984]
RANK=64
def string(s):
    b=s.encode()
    return struct.pack('<Q',len(b))+b
def serialize(rows):
    meta={'general.architecture':'qwen4exp','general.type':'adapter',
          'general.name':'Qwen4 Q4_K_M K projection recovery r64',
          'adapter.type':'lora','adapter.lora.alpha':float(RANK)}
    header=b'GGUF'+struct.pack('<IQQ',3,len(rows),len(meta))
    for k,v in meta.items():
        header+=string(k)
        header+=struct.pack('<I',8)+string(v) if isinstance(v,str) else struct.pack('<If',6,v)
    body=bytearray()
    for name,w in rows.items():
        assert len(body)%32==0 and w.dtype==np.dtype('<f2')
        header+=string(name)+struct.pack('<IQQIQ',2,w.shape[1],w.shape[0],1,len(body))
        body.extend(w.tobytes(order='C'))
    return header+bytes(-len(header)%32)+body
def create():
    if not MODEL.exists() or MODEL.stat().st_size!=36007915296: raise ValueError('missing or partial base')
    with MODEL.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA: raise ValueError('wrong base digest')
    lib=ct.CDLL(str(Path('runtime/ggml-base.dll').resolve(strict=True)))
    decode=lib.dequantize_row_q4_K
    decode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int64]
    decode.restype=None
    records=json.loads((CACHE/'index.json').read_text('utf-8'))
    rows={}
    report={}
    with MODEL.open('rb') as f:
        header=f.read(11005216)
        for i,offset in zip(LAYERS,OFFSETS):
            buf=(CACHE/f'k{i}.bf16').read_bytes()
            ref=records[f'model.language_model.layers.{i}.self_attn.k_proj.weight']
            assert hashlib.sha256(buf).hexdigest()==ref['sha256']
            name=f'blk.{i}.attn_k.weight'
            assert string(name)+struct.pack('<IQQIQ',2,2048,512,12,offset) in header
            w=(np.frombuffer(buf,'<u2').astype('<u4')<<16).view('<f4').reshape(512,2048)
            f.seek(11005216+offset)
            raw=f.read(589824)
            assert len(raw)==589824
            approx=np.empty_like(w)
            decode(raw,approx.ctypes.data,approx.size)
            delta=w-approx
            u,s,v=np.linalg.svd(delta,full_matrices=False)
            root=np.sqrt(s[:RANK])
            a=(root[:,None]*v[:RANK]).astype('<f2')
            b=(u[:,:RANK]*root).astype('<f2')
            rows[name+'.lora_a']=a
            rows[name+'.lora_b']=b
            norm=np.linalg.norm(w)
            before=float(np.linalg.norm(delta)/norm)
            after=float(np.linalg.norm(delta-b.astype('f')@a.astype('f'))/norm)
            assert 0<after<before<0.25
            report[name]=dict(before=before,after=after)
            print(name,round(before,5),round(after,5),flush=True)
    data=serialize(rows)
    sha=hashlib.sha256(data).hexdigest()
    dest=Path('q4-k64.gguf')
    with dest.open('xb') as f:f.write(data)
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==sha
    Path('k64.json').write_text(json.dumps(dict(metrics=report,sha256=sha,bytes=len(data),base=SHA),indent=2))
    print(len(data),sha)
if __name__=='__main__':create()
