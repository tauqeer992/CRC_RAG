import argparse,json
from pathlib import Path
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.statistical import evaluate_seeds,summarize_seeds,confidence_diagnostics

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/experiment.yaml')
    parser.add_argument('--seeds',type=int,default=30)
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    records=json.loads(Path(cfg['data']['traces_path']).read_text())
    runs=evaluate_seeds(records,cfg,args.seeds)
    summary=summarize_seeds(runs)
    bins,diagnostics=confidence_diagnostics(records,cfg)
    tables=Path(cfg['outputs']['tables_dir']);plots=Path(cfg['outputs']['plots_dir'])
    tables.mkdir(parents=True,exist_ok=True);plots.mkdir(parents=True,exist_ok=True)
    runs.to_csv(tables/'seed_level_results.csv',index=False)
    summary.to_csv(tables/'seed_summary.csv',index=False)
    bins.to_csv(tables/'confidence_reliability_bins.csv',index=False)
    (tables/'confidence_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    x=summary['alpha'].to_numpy()
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    axs[0].plot(x,x,'k--',label='Target alpha')
    for prefix,label in [('risk','CRC'),('naive_risk','Naive')]:
        y=summary[prefix+'_mean'].to_numpy();lo=summary[prefix+'_p025'].to_numpy();hi=summary[prefix+'_p975'].to_numpy()
        axs[0].plot(x,y,'o-',label=label);axs[0].fill_between(x,lo,hi,alpha=.2)
    axs[0].set(xlabel='Target risk alpha',ylabel='Mean response-level false discovery loss',title='30-seed risk (2.5%-97.5% seed quantiles)');axs[0].legend()
    for prefix,label in [('recall','CRC'),('naive_recall','Naive')]:
        y=summary[prefix+'_mean'].to_numpy();lo=summary[prefix+'_p025'].to_numpy();hi=summary[prefix+'_p975'].to_numpy()
        axs[1].plot(x,y,'o-',label=label);axs[1].fill_between(x,lo,hi,alpha=.2)
    axs[1].set(xlabel='Target risk alpha',ylabel='Mean supported-claim recall',title='30-seed utility (2.5%-97.5% seed quantiles)');axs[1].legend()
    for ax in axs:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(plots/'multiseed_risk_recall.png',dpi=200);plt.close(fig)
    valid=bins[bins['count']>0]
    fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'k--',label='Perfect reliability')
    ax.plot(valid['mean_confidence'],valid['support_frequency'],'o-',label='Observed bins')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean score (treated as confidence)',ylabel='Observed support fraction',title='Descriptive score reliability');ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(plots/'confidence_reliability.png',dpi=200);plt.close(fig)
    print('Saved 30-seed results and confidence diagnostics to',tables,'and',plots)
    print('Note: seed quantiles are descriptive, not formal coverage guarantees.')

if __name__=='__main__':main()
