import json,os,math
B=os.path.expanduser('~/adam-study-v2/evaluator/adam/results/bench/scaled')
R='./adam/results/bench/scaled'
M="sf_dog sf_prodigy sf_sfadam zm_nadam zm_amsgrad zm_adabelief zm_adan zm_adan2 zm_adopt zm_adopt_clip zm_ademamix zm_lion zp_adahessian zp_sophia zp_shampoo zp_soap zv_mars zv_vradam zv_vradam_sr".split()
for lam in ('main','ill'):
    print('#####',lam)
    for m in M:
        print('##',m)
        for ds in sorted(os.listdir(f'{B}/{lam}')):
            f=f'{B}/{lam}/{ds}/{m}.json'
            if not os.path.exists(f): print('  ',ds,'-- absent'); continue
            j=json.load(open(f)); t=j['tuned']
            if not t: print(ds,'no tuned'); continue
            sel={k:float('%.3g'%v) for k,v in t['selected'].items()}
            edge=[k for k,v in t['selected_at_edge_of_tried_values'].items() if v]
            vals={k:sorted({c['cfg'][k] for c in t['tuning']}) for k in sel}
            rng={k:('%.3g'%v[0],'%.3g'%v[-1]) for k,v in vals.items()}
            s=t['summary']
            def g(x):
                return ' '.join(str(s[x].get(k)) for k in s[x])[:60] if x in s else '.'
            gaps=sorted(r['points'][-1][2] for r in t['runs'])
            print('  ',f"{ds:10s}",sel,'edge',edge,'range',rng,'cfgs',t['configurations'],'ext',t['extension_configurations'],'reach',t['configurations_reaching_target'],'div',t['configurations_diverged'],'medgap %.1e'%gaps[len(gaps)//2],'|',g('0.001'),'|',g('1e-06'),'|',j.get('targets_of_method'))
