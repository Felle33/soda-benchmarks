"""The tile a reusable engine selects is a tile it accepts, and giving it back reproduces the selection.

For every pair of lanes and storage budget the outcome of the pass is predicted by feasible() below, a model of
the smallest admissible tile that is independent of the compiler (it was written by the second review of this
flow and agreed with the passes on every pair of the grid):
  add          a budget of at least 24 bytes per lane;
  gemm, conv   the lanes form an r x c block, r the largest divisor of the lanes not above their square root; some
               M x N with M a multiple of r and N of c, both powers of two from 8 to 128, must satisfy
               4*(2*M*8 + 2*8*N + 5*M*N) + 4096 <= budget.
A feasible pair must be selected, and giving the selected tile must reproduce the output byte for byte. An
infeasible pair must be rejected with the diagnostic of an insufficient budget. Any other failure of the pass,
and a selection where none is possible, fail the test: a selector failure is not counted as a small budget.
usage: tile_roundtrip.py <pass> <plugin> <input.mlir> <dialect-plugin or -> <add|gemm|conv>"""
import itertools,re,subprocess,sys
name,plugin,source,dialect,family=sys.argv[1:6]
LANES=[1,2,3,4,5,6,7,8,12,16,24,32,48,64,96,128,256]
BUDGETS=[24,96,1000,4095,4096,5504,6000,6400,24576,65536,98304,327680,1048576]
REJECTED=('storage budget cannot service requested lanes','invalid pointwise compute/storage budget')
def feasible(lanes,budget):
    if family=='add': return budget>=24*lanes
    r=max(d for d in range(1,int(lanes**.5)+1) if lanes%d==0); c=lanes//r; sizes=[8,16,32,64,128]
    return any(m%r==0 and n%c==0 and 4*(2*m*8+2*8*n+5*m*n)+4096<=budget for m in sizes for n in sizes)
def run(options):
    cmd=['mlir-opt',source,f'--load-pass-plugin={plugin}',f'--pass-pipeline=builtin.module({name}{{{options}}})']
    if dialect!='-': cmd.insert(2,f'--load-dialect-plugin={dialect}')
    r=subprocess.run(cmd,capture_output=True,text=True); return r.returncode,r.stdout,r.stderr
selected=rejected=0
for lanes,budget in itertools.product(LANES,BUDGETS):
    base=f'lanes={lanes} plm-bytes={budget}'
    rc,out,err=run(base)
    if not feasible(lanes,budget):
        assert rc!=0,f'{base}: no tile fits this budget, but the pass selected one'
        assert any(text in err for text in REJECTED),f'{base}: rejected, but not as an insufficient budget: {err.strip()[:300]}'
        rejected+=1; continue
    assert rc==0,f'{base}: a tile fits this budget, but the pass failed: {err.strip()[:300]}'
    tiles=set(re.findall(r'sodap\.hardware_tile_sizes = (\[\[[0-9, ]+\]\])',out))
    assert len(tiles)==1,(base,tiles)
    tile=tiles.pop().replace(' ','')
    rc2,out2,err2=run(f'{base} tile-sizes={tile}')
    assert rc2==0,f'{base}: selected {tile} but rejected it when given: {err2.strip()}'
    assert out2==out,f'{base}: giving the selected tile {tile} changed the output'
    selected+=1
assert selected>=20,selected
print(f'{name}: {selected} selections reproduced by giving the tile, {rejected} budgets too small')
