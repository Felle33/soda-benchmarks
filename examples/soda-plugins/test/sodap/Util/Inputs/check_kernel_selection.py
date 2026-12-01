import json,sys
report=json.load(open(sys.argv[1]))
valid=[(c['cost']['dma_cycles'],c['cost']['compute_iterations'],c['cost']['plm_bytes'],i)
       for i,c in enumerate(report['candidates']) if c['status']=='VALID']
assert report['selected']==min(valid)[-1]
assert all(c['cost']['plm_bytes']<=report['plm_budget'] for c in report['candidates'] if c['status']=='VALID')
assert isinstance(report['candidates'][report['selected']]['tiles'],list)
