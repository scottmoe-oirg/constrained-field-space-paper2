"""Regenerate the printed entries of every table in the paper from the analysis outputs and compare them with the
LaTeX source, cell by cell (numeric tokens). Also checks the stencil table and the App. E / App. G numbers exactly.

Usage: python verify.py <analysis root with outputs> <paper .tex>
Exit status 0 if every table matches."""
import sys, os, re, json, math
import numpy as np, pandas as pd
from fractions import Fraction as Fr
ROOT, TEX = sys.argv[1], sys.argv[2]
J = lambda *p: os.path.join(ROOT, *p)
ld = lambda *p: json.load(open(J(*p)))
KAP = ['00', '01', '02', '03', '04', '05']; MPI = [338, 362, 384, 405, 444, 693]


# ---------- formatting in the paper's conventions ----------
def r(v, d): return f'{v:.{d}f}'
def sg(v, d):
    s = f'{v:+.{d}f}'
    return s.replace('+', '-') if s[1:] == f'{0:.{d}f}' and v < 0 else s
def pe(v, e, d):
    """value(error) with d decimals; error in units of the last digit, or in decimal form when it is >= 1."""
    E = round(e*10**d)
    if d > 0 and E >= 10**d: return f'{v:.{d}f}({e:.{d}f})'
    return f'{v:.{d}f}({E})'
def spe(v, e, d): return ('+' if round(v, d) >= 0 else '') + pe(v, e, d) if v >= 0 else pe(v, e, d)
def two(st):
    """round a 'value(error)' string to a two-digit error, as printed in the paper"""
    v, e = st.rstrip(')').split('('); d = len(v.split('.')[1]) if '.' in v else 0
    if len(e) > 2: d -= len(e)-2; return pe(float(v), int(e)*10**-(d+len(e)-2), max(d, 0))
    return st
def sci(v, n=2):
    m, x = f'{v:.{n-1}e}'.split('e'); return f'{m}x10^{int(x)}'


# ---------- reading the tables from the paper ----------
TOK = re.compile(r'[-+]?\d+\.?\d*(?:x10\^-?\d+)?')
def clean(s):
    s = re.sub(r'\$\^\{([^}]*)\}_\{([^}]*)\}\$', r' \1 \2 ', s)                       # $^{+a}_{-b}$
    s = s.replace('\\times10^{', 'x10^').replace('\\times10^', 'x10^').replace('$', '').replace('\\,', ' ').replace('\\pm', ' ')
    s = re.sub(r'x10\^([-\d]+)\}', r'x10^\1', s); s = s.replace('^{+', ' +').replace('}_{', ' ')
    s = re.sub(r'\^\*', '', s); s = s.replace('--', ' ').replace('[', ' ').replace(']', ' ').replace('/', ' ')
    return s
def paper_rows(label):
    t = open(TEX).read(); i = t.index('\\label{%s}' % label); body = t[i:t.index('\\end{tabular}', i)]
    body = body[body.index('\\midrule')+len('\\midrule'):]
    rows = []
    for line in body.split('\\\\'):
        line = line.replace('\\midrule', '').replace('\\bottomrule', '').strip()
        if not line or 'multicolumn' in line: continue
        rows.append(TOK.findall(clean(line)))
    return rows
def gen_tokens(rows): return [TOK.findall(clean(' & '.join(x))) for x in rows]
def norm(tok):
    if 'x10^' in tok: m, x = tok.split('x10^'); return f'{float(m)}e{int(x)}'
    try: return repr(float(tok))
    except ValueError: return tok

REPORT = []
def check(label, rows, skip_cols=None):
    P = paper_rows(label); G = gen_tokens(rows); bad = []
    if len(P) != len(G): bad.append(f'row count {len(G)} vs paper {len(P)}')
    for i, (p, g) in enumerate(zip(P, G)):
        if [norm(x) for x in p] != [norm(x) for x in g]: bad.append(f'row {i+1}: paper {p} | regenerated {g}')
    REPORT.append((label, not bad, bad)); return not bad


# ---------- Table I: ensemble (fixed text; conversion constant and magnetic lengths recomputed) ----------
def t_ensemble():
    import importlib.util; sys.path.insert(0, ROOT); import beta_pipe as bp
    lB = [1/math.sqrt(3*0.001364*f) for f in (1, 2, 4, 8)]
    ok = abs(bp.K+0.013151) < 5e-7 and [round(x, 1) for x in lB] == [15.6, 11.1, 7.8, 5.5]
    REPORT.append(('tab:ensemble (K, l_B)', ok, [] if ok else [f'K={bp.K}, lB={lB}']))

# ---------- Table II: injection ----------
def t_injection():
    I = ld('injection.json'); rows = []
    names = [('O6', 'O6'), ('O8', 'O8'), ('O4', 'O4'), ('$f=1$ only', 'f=1'), ('$f=4$ only', 'f=4'), ('$f=8$ only', 'f=8')]
    def cell(v, s):
        return r(v, 4) if s == 'S1' or (s == 'S2' and abs(v-1) < 1e-3) else r(v, 3)
    for lab, key in names:
        row = [lab]
        for m in ('338', '693'):
            for s in ('S1', 'S2', 'S3'): row.append(cell(I[f'pipe_{m}'][s][key], s))
        rows.append(row)
    def cw(v):
        if abs(v-1) < 5e-3: return '1.00'
        if abs(v) >= 10: return f'{v:.2g}' if abs(v) < 100 else str(int(round(v, -1)))
        return f'{v:.1f}' if abs(v) < 1 and abs(v) > 0.6 else f'{v:.2f}'
    for key in ('cov-O4', 'cov-O6'):
        row = ['covariance-weighted, ' + key[-2:]]
        for m in ('338', '693'):
            for s in ('S1', 'S2', 'S3'): row.append(cw(I[f'pipe_{m}'][s][key]))
        rows.append(row)
    row = ['$T^2_{\\rm O4}$']
    for m in ('338', '693'):
        o = I[f'indep_{m}']; row += [r(o['orig']['T2_O4'], 1), sci(o['S2']['T2_O4']), sci(o['S3']['T2_O4'])]
    rows.append(row); row = ['$T^2_{\\rm O6}$']
    for m in ('338', '693'):
        o = I[f'indep_{m}']; row += [f"{o['S1']['T2_O6']:.2f} ({o['S1']['p_O6']:.2f})", f"{o['S2']['T2_O6']:.2f} ({o['S2']['p_O6']:.2f})", sci(o['S3']['T2_O6'])]
    rows.append(row); check('tab:injection', rows)

# ---------- Table III: error calibration ----------
def t_errcal():
    S = pd.read_csv(J('step2', 'step2_error_calibration.csv')); T = ld('t2fix', 'indep_beta_k00_k05.json'); rows = []
    for (m, k), (_, s) in zip((('338', 'k00'), ('693', 'k05')), S.iterrows()):
        fx, pr = T[f'{k}_fixed'], T[f'{k}_reest']
        pf = f"{fx['p_O6']:.2f}" if fx['p_O6'] > 0.01 else sci(fx['p_O6'])
        rows.append([m, r(s.beta_O6, 3), r(s.se_fixed, 3), r(s.se_prod, 3), r(s.se_boot, 3), f'{s.cover68:.2f} / {s.cover95:.2f}',
                     f"{fx['T2_O6']:.2f} ({pf})" if fx['T2_O6'] < 10 else f"{fx['T2_O6']:.1f} ({pf})",
                     f"{pr['T2_O6']:.2f} ({pr['p_O6']:.2f})", r(s.q95_Tb, 2)])
    check('tab:errcal', rows)

# ---------- Table IV: mocks ----------
def t_mocks():
    M = pd.read_csv(J('step5_v3_mocks.csv')); rows = []
    for k, m in (('0', '338'), ('4', '444'), ('5', '693')):
        for s in ('S1', 'S2', 'S3'):
            q = lambda est: M[(M.k.astype(int).astype(str) == k) & (M.scen == s) & (M.est == est)].iloc[0]
            p, a, b = q('production'), q('corrle4_D14_20'), q('corrle4_D12_18')
            rows.append([m if s == 'S1' else '', 'M'+s[1], f'{sg(p.bias, 2)} ({p.cov68:.2f}/{p.cov95:.2f})',
                         f'{sg(a.bias, 2)} ({a.cov68:.2f}/{a.cov95:.2f}) [{a.bc_cov68:.2f}/{a.bc_cov95:.2f}]',
                         f'{sg(b.bias, 2)} ({b.cov68:.2f}/{b.cov95:.2f}) [{b.bc_cov68:.2f}/{b.bc_cov95:.2f}]'])
    check('tab:mocks', rows)

# ---------- Table V: stress tests ----------
def t_stress():
    V = pd.read_csv(J('paired', 'v4_summary.csv')); rows = []
    order = [('M2 new', 'v4fresh', 'S2'), ('M4', 'v4', 'S4'), ('M7', 'v4', 'S7'), ('M8', 'v4', 'S8'), ('M9', 'v4', 'S9'),
             ('M10', 'v4', 'S10'), ('M5', 'v4', 'S5'), ('M6', 'v4', 'S6')]
    def rng(a, b, d=1):
        lo, hi = sorted((a, b)); L, H = f'{lo:.{d}f}', f'{hi:.{d}f}'
        return L if L == H else f'{L}--{H}'
    for lab, tag, s in order:
        a = V[(V.tag == tag) & (V.k == 0) & (V.scen == s)].iloc[0]; b = V[(V.tag == tag) & (V.k == 5) & (V.scen == s)].iloc[0]
        kn = '1' if not np.isfinite(a.rhoN) else rng(a.rhoN, b.rhoN); kd = '1' if not np.isfinite(a.rhoD) else rng(a.rhoD, b.rhoD)
        rows.append([lab, kn, kd, f'{sg(a.bc_bias, 2)} ({abs(a.bc_in_sigma):.1f})', f'{sg(b.bc_bias, 2)} ({abs(b.bc_in_sigma):.1f})',
                     f'{b.cov68:.2f}/{b.cov95:.2f}'])   # coverage at 693 MeV (caption)
    rows[0][0] = 'M2'; check('tab:stress', [[c.replace('M2 new', 'M2') for c in x] for x in rows])

# ---------- Table VI: recipes ----------
def t_recipes():
    A = pd.read_csv(J('andrei_faithful.csv')); C = pd.read_csv(J('conventional_comparison.csv')); P = pd.read_csv(J('production.csv'))
    rows = []
    for k, m in ((0, '338'), (4, '444'), (5, '693')):
        p = P[P.kappa_index.astype(int) == k].iloc[0]
        rec = RECIPE(A, C, k)
        # null-test p from the exact-minimum fits (t2fix/indep_beta.py): the O6 null contrast is ~900x smaller than z and its
        # p-value is sensitive to the production fitter's stopping tolerance at the 0.02 level (0.75 vs 0.73 at 444 MeV)
        T = {**ld('t2fix', 'indep_beta_k00_k05.json'), **ld('t2fix', 'indep_beta_k01_k02_k03_k04.json')}
        rows.append([m, *rec, pe(p.f1, p.f1_se, 3), pe(p.f4, p.f4_se, 3), pe(p.f8, p.f8_se, 3), pe(p.O6, p.O6_se, 3), f"{T[f'k{k:02d}_reest']['p_O6']:.2f}"])
    check('tab:recipes', rows)

# ---------- Table VII: Delta partners ----------
def t_partners():
    D = pd.read_csv(J('delta_partner_control_v3.csv')); rows = []
    for m in (337.7, 693.0):
        for st in ('Delta0', 'Delta+', 'Delta++', 'Delta-'):
            x = D[(D.mpi == m) & (D.state == st)].iloc[0]
            rows.append([str(round(m)) if st == 'Delta0' else '', st.replace('Delta', ''), two(x.G4_t20), two(x.G8_t20), two(x.dEeff8_12to20)])
    # the state and partner columns carry no numbers apart from the m_pi label
    P = paper_rows('tab:partners'); G = gen_tokens(rows)
    def same(p, g):   # the paper rounds some entries to a one-digit error: accept g rounded to p's precision
        if len(p) != len(g): return False
        for x, y in zip(p, g):
            if norm(x) == norm(y): continue
            d = len(x.split('.')[1]) if '.' in x else 0
            if '.' in y and abs(round(float(y), d)-float(x)) < 1e-12: continue
            if '.' not in x and '.' not in y and abs(round(int(y)/10**(len(y)-len(x)))-int(x)) == 0: continue
            return False
        return True
    bad = [f'row {i+1}: {p} | {g}' for i, (p, g) in enumerate(zip(P, G)) if not same(p, g)]
    REPORT.append(('tab:partners', not bad and len(P) == len(G), bad))

# ---------- Table VIII: transition ----------
def t_transition():
    N = ld('p2_v3_numbers.json'); rows = []
    for x in N:
        rows.append([str(round(x['mpi'])), pe(x['gap'], x['gap_se'], 0), pe(x['g'], x['g_se'], 2), pe(x['mu'], x['mu_se'], 2),
                     pe(x['bp'], x['bp_se'], 2), pe(x['dga'], x['dga_se'], 2)])
    check('tab:transition', rows)

# ---------- Table IX: neutron-only fits ----------
def t_twostate():
    W = ['GDg 6:20', 'GD 8:20', 'GD 10:20', 'GD 12:20']; rows1, rows2 = [], []
    se = lambda v: float(np.sqrt((len(v)-2)/(len(v)-1)*np.sum((v[1:]-v[1:].mean())**2)))
    for k, m in zip(KAP, MPI):
        P = ld('paired', f'paired_{k}_geo.json'); tl = np.array(P['two_level']); Jn = len(tl)-1
        sej = lambda v: float(np.sqrt((Jn-1)/Jn*np.sum((v[1:]-v[1:].mean())**2)))
        vals = [np.array(P[w]['beta']) for w in W]; O = ld('paired', 'overlap_sys.json')['data'][k]
        rows1.append([str(m)] + [pe(v[0], sej(v), 2) for v in vals] + [pe(O['amp_ratio'], O['amp_ratio_se'], 2), pe(tl[0], sej(tl), 2)])
        rows2.append([str(m)] + [spe(v[0]-tl[0], sej(v-tl), 2) for v in vals])
    check('tab:twostate', rows1+rows2)

# ---------- Table X: diagnostic ----------
def t_diag():
    O = ld('paired', 'overlap_sys.json')['data']; E = ld('paired', 'eq14_check.json'); rows = []
    d0, d5 = O['00'], O['05']
    rows.append(['data', pe(d0['amp_ratio'], d0['amp_ratio_se'], 2), pe(d5['amp_ratio'], d5['amp_ratio_se'], 2)])
    for s in ('S1', 'S2', 'S3'):
        row = ['M'+s[1]]
        for k, d in (('00', d0), ('05', d5)):
            v = np.array([q['GD 8:20'][1] for q in ld(f'nonly_v3_{k}_{s}.json')])
            row += [f"{v.mean():.2f} {v.std(ddof=1):.2f} ({E[f'{k}_{s}']['GD 8:20']['amp_ratio'][0]:.2f})", f"{np.mean(v >= d['amp_ratio']):.2f}"]
        rows.append(row)
    check('tab:diag', rows)

# ---------- Table XI: overlap coverage ----------
def t_ovcov():
    C = pd.read_csv(J('paired', 'overlap_coverage.csv')); rows = []
    for lab, s in (('M2 (new)', 'S2'), ('M4', 'S4'), ('M7', 'S7'), ('M8', 'S8'), ('M9', 'S9'), ('M10', 'S10'), ('M5', 'S5'), ('M6', 'S6')):
        a = C[(C.k == 0) & (C.scen == s)].iloc[0]; b = C[(C.k == 5) & (C.scen == s)].iloc[0]
        b0 = lambda v: '0.00' if abs(v) < 0.005 else sg(v, 2)
        rows.append([lab.replace('M2 (new)', 'M2'), str(int(a.n)), b0(a.bias), f'{a.cov68:.2f}/{a.cov95:.2f}', f'{a.cov95_fixed_data_sys:.2f}',
                     b0(b.bias), f'{b.cov68:.2f}/{b.cov95:.2f}', f'{b.cov95_fixed_data_sys:.2f}'])
    check('tab:ovcov', rows)

# ---------- Tables XII and XIII: budget and results ----------
def t_budget():
    S = ld('step5_v4.json'); P = pd.read_csv(J('production.csv')); rows, res = [], []
    for k in KAP:
        x = S[k]; s = x['sys']; m = str(round(x['mpi']))
        star = '' if k in ('00', '04', '05') else '*'
        rows.append([m, r(x['raw'], 2), sg(x['bias_corr'], 2)+star, r(x['bias_corr_sig'], 2), r(x['central'], 2), r(x['stat'], 2),
                     f"+{s['fit range'][0]:.2f} {s['fit range'][1]:+.2f}".replace('+-', '-'), sg(s['Delta window 12:18'], 2),
                     f"+{s['transition window'][0]:.2f} -{abs(s['transition window'][1]):.2f}", sg(s['coupling (all fields)'], 2),
                     r(s['overlap transfer'], 2), r(x['trunc_bound'], 3), f"+{x['sys_up']:.2f} -{x['sys_dn']:.2f}", r(x['scale'], 2)])
        p = P[P.kappa_index.astype(int) == int(k)].iloc[0]
        res.append([m, pe(p.O6, p.O6_se, 2), pe(x['raw'], x['stat_jk'], 2), f"{pe(x['central'], x['stat'], 2)} +{x['sys_up']:.2f} -{x['sys_dn']:.2f} ({round(100*x['scale'])})",
                    f"{pe(x['lo'], x['lo_se'], 2)}, {pe(x['hi'], x['hi_se'], 1 if x['hi_se'] >= 1 else 2)}"])
    check('tab:budget', rows); check('tab:results', res)

# ---------- Table XIV: stencils (exact) ----------
def t_stencils():
    x = [Fr(1), Fr(4), Fr(16), Fr(64)]; ok = True; msg = []
    W = {2: [Fr(1)], 4: [Fr(4, 3), Fr(-1, 3)], 6: [Fr(64, 45), Fr(-4, 9), Fr(1, 45)], 8: [Fr(4096, 2835), Fr(-64, 135), Fr(4, 135), Fr(-1, 2835)]}
    expect = {2: (1, Fr(1)), 4: (-4, Fr(5, 3)), 6: (64, Fr(85, 45)), 8: (-4096, None)}
    for n, w in W.items():
        p = n//2-1; mom = [sum(wi*xi**j for wi, xi in zip(w, x)) for j in range(p+2)]
        good = mom[0] == 1 and all(m == 0 for m in mom[1:p+1]) and mom[p+1] == expect[n][0]
        sab = float(sum(abs(v) for v in w)); good &= abs(sab-{2: 1, 4: 1.667, 6: 1.889, 8: 1.949}[n]) < 5e-4
        ok &= good; msg.append(f'O{n}: moments {mom}, sum|w| {sab:.4f}')
    nv = [-64, 84, -21, 1]; ok &= all(sum(a*xi**j for a, xi in zip(nv, x)) == 0 for j in range(3))
    REPORT.append(('tab:stencils', ok, [] if ok else msg))

# ---------- App. E numbers, App. G radii, LP interval ----------
def t_appendix():
    K = 0.013151; eta = 0.001364; S = ld('step5_v4.json'); msgs = []
    g, D = S['00']['g'], S['00']['gap']; fc = D/(2*g*eta); bp = K*g*g/D
    ok = round(g, 3) == 5.468 and round(fc, 2) == 7.53 and round(bp, 2) == 3.50
    msgs.append(f'App E: g={g:.4f} f_c={fc:.3f} beta_para={bp:.3f}')
    spec = ld('radius', 'three', 'appG_models.json'); fcs = [round(m['f_c'], 3) for m in spec['models']]
    ok &= fcs == [round(m['f_c_stored'], 3) for m in spec['models']] and max(m['max_ratio_to_bound'] for m in spec['models']) < 0.54
    msgs.append(f'App G radii {fcs}')
    B = ld('radius', 'bracket', 'bracket_v3.json'); w = [B[f'00|{kk}|6.4']['width'] for kk in (1, 2)] + [B[f'05|{kk}|4.8']['width'] for kk in (1, 2)]
    ok &= round(min(w), 3) == 0.003 and round(max(w), 3) == 0.011 and all(B[k]['o6_inside'] for k in B if B[k])
    msgs.append(f'LP widths {np.round(w, 4)}')
    Q = ld('paired', 'window_joint_loo.json')
    pv = [Q['00'][s]['p_loo'] for s in ('S1', 'S2', 'S3')] + [Q['05'][s]['p_loo'] for s in ('S1', 'S2', 'S3')] + [Q['00']['S2']['p_indep'], Q['05']['S2']['p_indep']]
    ok &= [round(v, 2) for v in pv] == [0.24, 0.06, 0.05, 0.15, 0.0, 0.0, 0.04, 0.0]
    msgs.append(f'Q test p {pv}')
    REPORT.append(('App. E, App. G, Sec. IV E/F numbers', ok, msgs if not ok else msgs))

def t_text():
    """Numbers quoted in the running text and appendices (draft 17 additions)."""
    t = open(TEX).read(); msgs = []; ok = True
    def need(sub, what):
        nonlocal ok
        if sub not in t: ok = False; msgs.append(f'missing {what}: {sub}')
    # paired cross-field check of the time rise (time_field_check.py), window 10:20
    T = ld('time_field_check.json')
    for k, d in (('00', (3, 2, 2)), ('05', (3, 3, 2))):
        w = T[k]['windows']['10:20']
        for i, dd in zip((1, 2, 3), d): need(pe(w['ratio'][i], w['ratio_se'][i], dd), f'time-field ratio {k} f={[1,2,4,8][i]}')
    # O6 vs weakest-field precision cost and stencil agreement (production.csv)
    P = pd.read_csv(J('production.csv')); c = P.O6_se/P.f1_se-1
    need(f'{100*c.min():.2f}--{100*c.max():.2f}\\%', 'O6/f1 error range')
    dmax = max((P.O4-P.O6).abs().max(), (P.O8-P.O6).abs().max())
    need('$4\\times10^{-5}$', 'stencil agreement'); ok &= round(dmax*1e5) == 4
    msgs.append(f'max |O4-O6|,|O8-O6| = {dmax:.2e}')
    # App. F signed bias, direct evaluation
    S = ld('step5_v4.json'); K = 0.013151; eta = 0.001364
    phi = lambda u: 1/(1+math.sqrt(1+u)); W = (64/45, -4/9, 1/45)
    for k, ref in (('00', -0.00008), ('05', -0.0005)):
        g, D = S[k]['g'], S[k]['gap']; fc = D/(2*g*eta); bp = K*g*g/D
        db = 2*bp*(sum(w*phi((f/fc)**2) for w, f in zip(W, (1, 2, 4)))-0.5)
        ok &= db < 0 and abs(db-ref)/abs(ref) < 0.1; msgs.append(f'App F delta beta {k}: {db:.3e}')
    need('\\delta\\beta=2\\beta_{\\rm para}[\\sum_ic_i\\varphi(u_i)-\\tfrac12]', 'App F sign')
    # sqrt(sum w^2) of the stencils
    for v in ('1.374', '1.490', '1.521'): need(v, 'sqrt(sum w^2)')
    # Fig. 1 p-values come from the same exact-minimum output as Table III
    E = ld('t2fix', 'indep_beta_k00_k05.json'); need(f"{E['k05_fixed']['p_O6']*1e4:.1f}\\times10^{{-4}}", 'fixed-cov p (Table III)')
    REPORT.append(('Text numbers (time-field ratios, precision cost, App. F sign, stencil norms)', ok, msgs if not ok else msgs))

def RECIPE(A, C, k):
    """Archival notebook recipe (spin-averaged, 8B alone, archival factor 0.013047, window 15:33), its range over the 13
    symmetric windows, the same with spin-resolved correlators, and spin-averaged O6 (factor 0.013151)."""
    m = {0: 337.7, 4: 444.3, 5: 693.0}[k]; a = A[A.mpi == m]
    sa = a[a['corr'] == 'spin-averaged']; sr = a[a['corr'] == 'spin-resolved']
    w = sa[sa.window == '15:33'].iloc[0]; x = sr[sr.window == '15:33'].iloc[0]
    return [pe(w.beta_8B_fac, w.se_8B, 2), f'{sa.beta_8B_fac.min():.2f}--{sa.beta_8B_fac.max():.2f}', pe(x.beta_8B_fac, x.se_8B, 2),
            pe(w.beta_O6, w.se_O6, 2)]
if __name__ == '__main__':
    for f in (t_ensemble, t_injection, t_errcal, t_mocks, t_stress, t_recipes, t_partners, t_transition, t_twostate, t_diag, t_ovcov, t_budget, t_stencils, t_appendix, t_text):
        try: f()
        except Exception as e: REPORT.append((f.__name__, False, [f'error: {e!r}']))
    n_ok = sum(1 for _, ok, _ in REPORT if ok)
    for lab, ok, bad in REPORT:
        print(f"{'PASS' if ok else 'FAIL'}  {lab}")
        for b in bad[:12]: print('       ', b)
    print(f'{n_ok}/{len(REPORT)} checks pass'); sys.exit(0 if n_ok == len(REPORT) else 1)
