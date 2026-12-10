import numpy as np, time
import tb_lib as L, phaseB_dynamics as B
rng=np.random.default_rng(0)
M=rng.standard_normal((5000,2,3)); print('polar2 vs SVD, random:', np.abs(L.polar2(M)-L.polar_stack(M)).max(), flush=True)
r=rng.standard_normal((5000,2)); x=rng.standard_normal((5000,3)); M1=r[:,:,None]*x[:,None,:]
print('rank one path:', np.abs(L.polar2(M1,True)-L.polar_stack(M1)).max(), flush=True)
M2=M1+1e-9*M; print('near rank one (fallback):', np.abs(L.polar2(M2)-L.polar_stack(M2)).max(), flush=True)
print('zeros ->', np.abs(L.polar2(np.zeros((3,2,3)))).max(), flush=True)
for m in L.NOTABLE+("saga_muon_fixed","saga_muon_nuc","saga_euclid"):
    t=time.time(); r=B.run_task((m,4,2000,64,1,[250,500,1000,2000]))
    print(f"{m:16s} b=4 T=2000 C=64: gnorm(pooled tail)={B.gnorm(r['tail'][-1].mean(0)):.4f}  last-iterate dist={np.linalg.norm(r['last'][-1]-B.W_LS,axis=(1,2)).mean():.4f}  {time.time()-t:.1f}s", flush=True)
for b in (1, 8):
    t=time.time(); z=B.zero_task((b,0,100000,1))
    print(f'zeros b={b}:',{k:round(z[k]['gnorm'],5) for k in ('muon_b','muon_2b','corrected','naive')}, [z[k]['success'] for k in ('muon_b','muon_2b','corrected','naive')], 'exact LAD (b=1 only)', round(B.gnorm(L.weighted_lad(B.X,B.Y,B.W_LS)),5), f'{time.time()-t:.0f}s', flush=True)
