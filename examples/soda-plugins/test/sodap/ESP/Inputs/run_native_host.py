"""Run a compiled reusable-mode host natively. usage: run_native_host.py <generated dir> <input values...>
The inputs are filled in order with the given values (one value per input: every element gets it)."""
import ctypes,json,sys
from pathlib import Path
import numpy as np
r=Path(sys.argv[1]);p=json.loads((r/'graph.json').read_text())
lib=ctypes.CDLL(str(r/'native.so'));ptr=ctypes.POINTER(ctypes.c_float);asptr=lambda a:a.ctypes.data_as(ptr)
lib.forward_init.argtypes=[ptr];lib.forward_init.restype=ctypes.c_int64
lib.forward_run.argtypes=[ctypes.c_int64]+[ptr]*(len(p['input_elements'])+1)
lib.forward_close.argtypes=[ctypes.c_int64]
params=np.fromfile(r/'parameters.bin',dtype='<f4')
inputs=[np.full(n,float(v),np.float32) for n,v in zip(p['input_elements'],sys.argv[2:])]
assert len(inputs)==len(p['input_elements'])
out=np.full(p['output_elements'],np.nan,np.float32);ctx=lib.forward_init(asptr(params))
try:lib.forward_run(ctx,*map(asptr,inputs),asptr(out))
finally:lib.forward_close(ctx)
print('calls',' '.join(i['operator'] for i in p['invocations'] if i['execution']=='accelerator'))
print('result',' '.join(repr(float(x)) for x in out))
