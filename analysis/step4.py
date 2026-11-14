"""Step 4: mock coverage test of the neutron beta_M estimators.

Truth: neutron (+ optional excited state, + optional third field-mixed level) and Delta0 (+ optional excited state)
in the field, from the Hamiltonian per spin set s and field f
    H_s(f) = [[mN + zdia (eta f)^2 + odd_s(f),  w,              w3          ],
              [w,                                mD + eps_f,     0           ],
              [w3,                               0,              mN + gap3   ]],   w = g eta f, w3 = g3 eta f
neutron interpolator = level 0 (overlap |U_0k|^2), Delta interpolator = level 1 (overlap A_f |U_1k|^2).
Exact truth: beta_true = K * (zdia - g^2/gap - g3^2/gap3)   (B^2 coefficient of the lowest level; gap = mD - mN).

Noise: each mock takes the real per-configuration relative fluctuations delta = x/mean(x) - 1 of the four arrays the
analysis reads (neutron sets a,b; Delta0 zero field; Delta0 spin-aligned X,Y), on the 864 common configurations, and mixes
the 108 bins with a fresh Haar-random orthogonal matrix (the same matrix for every array and every config slot within a bin).
This keeps every second moment (t, field, spin set, neutron x Delta, within-bin autocorrelation) and gives new noise.
mock = model * (1 + delta_mixed).
"""
import numpy as np
from scipy.stats import ortho_group
from step3 import ETA, F, K, load, BIN

N_T = 48; T = np.arange(N_T, dtype=float)

# excited-state calibration (two-exponential fits, step-4 log): neutron 6:22, Delta 8:22
CAL = {'00': dict(aN=41.2, dN=0.786, aD=23.8, dD=0.628, mD2=0.6532),
       '05': dict(aN=30.2, dN=0.701, aD=18.1, dD=0.572, mD2=0.7709),
       '04': dict(aN=37.6, dN=0.761, aD=21.6, dD=0.608, mD2=0.6797)}


def calibrate(k):
    s = np.load(f'step3_k{k}.npz'); p = s['p_12'][0]
    eN = s['eN'][0]; odd = 0.5*(eN[0]-eN[1])                 # set a = +odd, set b = -odd
    return dict(mN=float(s['mN'][0]), mD1=float(s['mD'][0]), g=abs(float(p[0])), A=p[1:5].copy(), eps=p[5:9].copy(), odd=odd,
                **CAL[k])


def scenario(k, name, beta_true):
    c = calibrate(k)
    sc = dict(mN=c['mN'], g=c['g'], A=c['A'], eps=c['eps'], odd=c['odd'], g3=0., gap3=0.25, aN=0., dN=c['dN'], aD=0., dD=c['dD'])
    if name == 'S1':                       # exact two-level model, no excited states; mD = 12:18 single-exp value
        sc['mD'] = c['mD1']
    else:                                  # realistic: neutron and Delta excited states, true mD from the two-exp fit (lower)
        sc.update(mD=c['mD2'], aN=c['aN'], aD=c['aD'])
    if name == 'S3':                       # + third paramagnetic level coupled to the neutron only: beta_para3 = 0.5
        sc['g3'] = np.sqrt(0.5*sc['gap3']/abs(K))
    if name == 'S4':                       # + low-gap third level (1.5x the Delta gap), neutron only: beta_para3 = 0.5
        sc['gap3'] = 1.5*(sc['mD']-sc['mN']); sc['g3'] = np.sqrt(0.5*sc['gap3']/abs(K))
    if name in ('S5', 'S6', 'S7', 'S8', 'S9', 'S10'):   # excited states take part in magnetic transitions: N-Delta* (gx) and N*-Delta (gy),
        r = {'S5': 0.3, 'S6': -0.3, 'S7': 0.3, 'S8': -0.3, 'S9': 0.15, 'S10': -0.15}[name]   # interpolators overlap their own excited states
        sc['gx'] = r*sc['g']                                       # (Delta* changes the Delta interpolator's induced overlap
        sc['gy'] = -r*sc['g'] if name in ('S7', 'S8') else r*sc['g']   # onto the neutron; N* the neutron's onto the Delta)
    gap = sc['mD']-sc['mN']
    beta_para = abs(K)*sc['g']**2/gap+(abs(K)*sc['gx']**2/(gap+sc['dD']) if 'gx' in sc else 0.); beta_para3 = abs(K)*sc['g3']**2/sc['gap3'] if sc['g3'] else 0.
    sc['zdia'] = (beta_true-beta_para-beta_para3)/K
    sc.update(beta_true=beta_true, beta_para=beta_para, beta_para3=beta_para3, gap=gap, name=name)
    return sc


def levels(sc, s, i):
    f = F[i]; sign = 1 if s == 0 else -1
    h0 = sc['mN']+sc['zdia']*(ETA*f)**2+sign*sc['odd'][i]
    H = np.array([[h0, sc['g']*ETA*f, sc['g3']*ETA*f], [sc['g']*ETA*f, sc['mD']+sc['eps'][i], 0.], [sc['g3']*ETA*f, 0., sc['mN']+sc['gap3']]])
    E, U = np.linalg.eigh(H); return E, U, h0


def levels5(sc, s, i):
    """basis [N, Delta, X3, Delta*, N*]; returns E, U."""
    f = F[i]; sign = 1 if s == 0 else -1; e = ETA*f
    H = np.zeros((5, 5))
    H[0, 0] = sc['mN']+sc['zdia']*e**2+sign*sc['odd'][i]; H[1, 1] = sc['mD']+sc['eps'][i]; H[2, 2] = sc['mN']+sc['gap3']
    H[3, 3] = sc['mD']+sc['dD']+sc['eps'][i]; H[4, 4] = sc['mN']+sc['dN']+sign*sc['odd'][i]
    H[0, 1] = H[1, 0] = sc['g']*e; H[0, 2] = H[2, 0] = sc['g3']*e; H[0, 3] = H[3, 0] = sc['gx']*e; H[4, 1] = H[1, 4] = sc['gy']*e
    return np.linalg.eigh(H)


def model_means5(sc):
    mN, mD = sc['mN'], sc['mD']; zN = np.array([1, 0, 0, 0, np.sqrt(sc['aN'])]); zD = np.array([0, 1, 0, np.sqrt(sc['aD']), 0])
    C0 = np.exp(-mN*T)+sc['aN']*np.exp(-(mN+sc['dN'])*T)
    D0 = np.exp(-mD*T)+sc['aD']*np.exp(-(mD+sc['dD'])*T)
    N = np.zeros((2, 5, N_T)); DXY = np.zeros((2, 4, N_T))
    for s in range(2):
        N[s, 0] = C0
        for i in range(4):
            E, U = levels5(sc, s, i)
            N[s, 1+i] = (zN@U)**2@np.exp(-np.outer(E, T))
            DXY[s, i] = sc['A'][i]*(zD@U)**2@np.exp(-np.outer(E, T))
    return N[0], N[1], D0, DXY


def model_means(sc):
    if 'gx' in sc: return model_means5(sc)
    """mean arrays with the layout of load(): Na,Nb (5,48) [C0, Ceven_1..8B]; D0 (48,); DXY (2,4,48)."""
    mN, mD = sc['mN'], sc['mD']
    C0 = np.exp(-mN*T)+sc['aN']*np.exp(-(mN+sc['dN'])*T)
    D0 = np.exp(-mD*T)+sc['aD']*np.exp(-(mD+sc['dD'])*T)
    N = np.zeros((2, 5, N_T)); DXY = np.zeros((2, 4, N_T))
    for s in range(2):
        N[s, 0] = C0
        for i in range(4):
            E, U, h0 = levels(sc, s, i); sign = 1 if s == 0 else -1
            N[s, 1+i] = (U[0]**2)@np.exp(-np.outer(E, T))+sc['aN']*np.exp(-(mN+sc['dN']+sign*sc['odd'][i])*T)
            DXY[s, i] = sc['A'][i]*(U[1]**2)@np.exp(-np.outer(E, T))+sc['aD']*np.exp(-(mD+sc['dD']+sc['eps'][i])*T)
    return N[0], N[1], D0, DXY


def beta_O6_asymptotic(sc):
    """O6 of the exact lowest-level shift (spin-set average): truth up to the O(B^8) stencil remainder."""
    z = np.zeros(4)
    for i in range(4):
        lv = levels5 if 'gx' in sc else levels
        z[i] = np.mean([lv(sc, s, i)[0][0]-sc['mN'] for s in range(2)])/(ETA*F[i])**2
    return K*(np.array([64/45, -4/9, 1/45, 0])@z)


class Noise:
    def __init__(self, k):
        Na, Nb, D0, DXY = load(k); n = len(D0); self.J = n//BIN
        self.scale = {}
        arrs = dict(Na=Na, Nb=Nb, D0=D0, DXY=DXY); self.delta = {}
        for key, x in arrs.items():
            x = x[:self.J*BIN]; m = x.mean(0); d = x/m-1
            self.delta[key] = d.reshape(self.J, BIN, *d.shape[1:])      # (J, BIN, ...)
            self.scale[key] = m

    def mock(self, sc, rng):
        R = ortho_group.rvs(self.J, random_state=rng)
        Na, Nb, D0, DXY = model_means(sc)
        # match the overall normalisation of the data at t=12 (irrelevant for ratios; keeps magnitudes realistic)
        zN = self.scale['Na'][0, 12]/Na[0, 12]; zD = self.scale['D0'][12]/D0[12]
        out = {}
        for key, mu in (('Na', zN*Na), ('Nb', zN*Nb), ('D0', zD*D0), ('DXY', zD*DXY)):
            d = np.tensordot(R, self.delta[key], axes=(1, 0))             # (J, BIN, ...)
            out[key] = (mu[None, None]*(1+d)).reshape(self.J*BIN, *mu.shape)
        return out['Na'], out['Nb'], out['D0'], out['DXY']
