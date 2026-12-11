"""Step 2 table: neutron O6 beta errors and O6-null calibration, fixed vs production (re-estimated) vs full-pipeline bootstrap."""
import numpy as np, pandas as pd, json
from scipy import stats
import beta_pipe as bp
MPI = {'00': 337.7, '05': 693.0}; KAP = {'00': 0.1567, '05': 0.1546}
q95F = stats.f.ppf(.95, 1, 123)
rows = []
for k in ('00', '05'):
    v = np.load(f'variants_k{k}.npz'); b = np.load(f'boot_k{k}.npz')
    pr = bp.summarize(v['reest_b8_zf'], v['reest_b8_zj']); fx = bp.summarize(v['fixed_b8_zf'], v['fixed_b8_zj'])
    s16 = bp.summarize(v['reest_b16_zf'], v['reest_b16_zj'])
    S = [bp.summarize(zf, zj) for zf, zj in zip(b['zf'], b['zj'])]
    bb = np.array([s['beta_O6'] for s in S]); seb = np.array([s['se_O6'] for s in S])
    ub = np.array([s['u'] for s in S]); seub = np.array([s['se_u'] for s in S])
    Tb = ((ub-pr['u'])/seub)**2           # studentized, centred on the real-data value
    Zb = (bb-pr['beta_O6'])/seb
    n = len(bb)
    stab = {m: float((Tb[:m] >= pr['T2']).mean()) for m in (100, 200, 300, 400, n)}
    rows.append(dict(
        kappa=KAP[k], mpi_MeV=MPI[k], nboot=n, beta_O6=pr['beta_O6'],
        se_fixed=fx['se_O6'], se_prod=pr['se_O6'], se_prod_bin16=s16['se_O6'],
        se_boot=bb.std(ddof=1), median_se_jk_in_boot=float(np.median(seb)),
        boot_bias=bb.mean()-pr['beta_O6'],
        cover68=float((np.abs(Zb) < 1).mean()), cover95=float((np.abs(Zb) < 1.96).mean()),
        T2_fixed=fx['T2'], p_fixed=1-stats.f.cdf(fx['T2'], 1, 123),
        T2_prod=pr['T2'], p_prod=1-stats.f.cdf(pr['T2'], 1, 123),
        p_boot=float((Tb >= pr['T2']).mean()), q95_Tb=float(np.quantile(Tb, .95)), q95_F=q95F,
        frac_Tb_gt_q95F=float((Tb > q95F).mean()),
        sd_ub_over_se_prod=float(ub.std(ddof=1)/pr['se_u']), sd_ub_over_se_fixed=float(ub.std(ddof=1)/fx['se_u']),
        mad_ub_over_se_prod=float(1.4826*np.median(np.abs(ub-np.median(ub)))/pr['se_u']),
        mad_ub_over_se_fixed=float(1.4826*np.median(np.abs(ub-np.median(ub)))/fx['se_u']),
        p_boot_stability=json.dumps(stab)))
d = pd.DataFrame(rows); d.to_csv('step2_error_calibration.csv', index=False)
pd.set_option('display.width', 250); print(d.T.to_string())
