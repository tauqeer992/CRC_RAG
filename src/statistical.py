"""Multi-seed split CRC and descriptive confidence diagnostics."""
import numpy as np
import pandas as pd
from src.uq_metrics import attach_scores
from src.conformal_crc import calibrate_split_crc, response_false_discovery_loss


def evaluate_seeds(records, cfg, n_seeds=30):
    if n_seeds < 2: raise ValueError('At least two seeds required for variability estimates')
    scored = attach_scores(records, method=cfg['uq']['method'], weights=cfg['uq'].get('weights'))
    in_dist = [r for r in scored if r.get('domain','in_distribution') == 'in_distribution']
    if len(in_dist) < 4: raise ValueError('Need at least four in-distribution responses')
    fraction = cfg['data']['calibration_fraction']
    if not 0 < fraction < 1: raise ValueError('calibration_fraction must be between 0 and 1')
    split = int(len(in_dist)*fraction)
    if not 0 < split < len(in_dist): raise ValueError('Calibration and test must both be nonempty')
    rows=[]
    for seed in range(cfg['project']['seed'], cfg['project']['seed']+n_seeds):
        perm=np.random.default_rng(seed).permutation(len(in_dist))
        cal=[in_dist[i] for i in perm[:split]]
        test=[in_dist[i] for i in perm[split:]]
        for alpha in cfg['conformal']['target_alphas']:
            lam=calibrate_split_crc(cal,alpha,grid_resolution=cfg['conformal']['grid_resolution'],loss_bound=cfg['conformal']['loss_bound'])
            losses=[response_false_discovery_loss(r['claims'],lam) for r in test]
            naive=[response_false_discovery_loss(r['claims'],1-alpha) for r in test]
            risk=float(np.mean([x[0] for x in losses])); recall=float(np.mean([x[1] for x in losses]))
            rows.append(dict(seed=seed,alpha=float(alpha),threshold=lam,risk=risk,recall=recall,naive_risk=float(np.mean([x[0] for x in naive])),naive_recall=float(np.mean([x[1] for x in naive])),empirical_exceeds_target=bool(risk>alpha)))
    return pd.DataFrame(rows)


def summarize_seeds(df):
    rows=[]
    for alpha,g in df.groupby('alpha',sort=True):
        row={'alpha':float(alpha),'n_seeds':len(g),'fraction_exceeding_target':float(g['empirical_exceeds_target'].mean())}
        for col in ['risk','recall','naive_risk','naive_recall','threshold']:
            vals=g[col].to_numpy(dtype=float)
            row[col+'_mean']=float(np.mean(vals))
            row[col+'_sd']=float(np.std(vals,ddof=1))
            row[col+'_p025']=float(np.quantile(vals,0.025))
            row[col+'_p975']=float(np.quantile(vals,0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def confidence_diagnostics(records, cfg, n_bins=10):
    """Descriptive reliability, not a trained probability calibrator."""
    scored=attach_scores(records,method=cfg['uq']['method'],weights=cfg['uq'].get('weights'))
    claims=[c for r in scored if r.get('domain','in_distribution')=='in_distribution' for c in r['claims']]
    if not claims: raise ValueError('No in-distribution claims')
    p=np.array([c['confidence'] for c in claims],dtype=float)
    y=np.array([int(c['is_supported']) for c in claims],dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p<0)|(p>1)): raise ValueError('Scores must be finite in [0,1]')
    bins=np.minimum((p*n_bins).astype(int),n_bins-1)
    rows=[];ece=0.
    for b in range(n_bins):
        mask=bins==b; count=int(mask.sum())
        if count:
            mean_p=float(p[mask].mean()); freq=float(y[mask].mean());ece+=count/len(p)*abs(mean_p-freq)
        else:mean_p=freq=float('nan')
        rows.append(dict(bin=b,lower=b/n_bins,upper=(b+1)/n_bins,count=count,mean_confidence=mean_p,support_frequency=freq))
    high=p>=0.8
    summary={'claims':len(p),'brier_score':float(np.mean((p-y)**2)),'ece':float(ece),'high_confidence_cutoff':0.8,'high_confidence_claims':int(high.sum()),'unsupported_among_high_confidence':int(np.sum(high & (y==0))),'unsupported_rate_high_confidence':float(np.mean(y[high]==0)) if high.any() else None}
    return pd.DataFrame(rows),summary
