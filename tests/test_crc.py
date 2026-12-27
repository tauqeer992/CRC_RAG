import numpy as np
import pytest
from src.conformal_crc import response_false_discovery_loss,calibrate_split_crc
from src.uq_metrics import attach_scores,compute_claim_score
from src.statistical import evaluate_seeds,summarize_seeds,confidence_diagnostics

def claim(conf,supported):return {'confidence':conf,'is_supported':supported}
def test_loss_and_recall():
    assert response_false_discovery_loss([claim(.9,True),claim(.8,False)],.8)==(.5,1.)
def test_abstention():
    assert response_false_discovery_loss([claim(.2,True)],.9)==(0.,0.)
def test_no_supported_claims():
    assert response_false_discovery_loss([claim(.2,False)],.9)==(0.,1.)
def test_empty_calibration():
    with pytest.raises(ValueError):calibrate_split_crc([],alpha=.1)
def test_threshold_range():
    records=[{'claims':[claim(.1,False),claim(.9,True)]} for _ in range(20)]
    assert 0<=calibrate_split_crc(records,.2)<=1
def test_scores_do_not_mutate():
    rec=[{'claims':[{'self_consistency':.8,'norm_logprob':.5,'nli_entailment':.6,'is_supported':True}]}]
    scored=attach_scores(rec)
    assert 'confidence' not in rec[0]['claims'][0]
    assert 0<=scored[0]['claims'][0]['confidence']<=1
def test_invalid_uq():
    with pytest.raises(ValueError):compute_claim_score({},'invalid')
def test_reproducibility_and_diagnostics():
    cfg={'project':{'seed':42},'data':{'calibration_fraction':.5},'uq':{'method':'hybrid_mean'},'conformal':{'target_alphas':[.1,.2],'grid_resolution':30,'loss_bound':1.}}
    records=[]
    for i in range(20):
        records.append({'domain':'in_distribution','claims':[{'self_consistency':i/20,'norm_logprob':i/20,'nli_entailment':i/20,'is_supported':i%2==0}]})
    a=evaluate_seeds(records,cfg,3);b=evaluate_seeds(records,cfg,3)
    assert a.equals(b)
    assert len(a)==6
    assert len(summarize_seeds(a))==2
    bins,diag=confidence_diagnostics(records,cfg)
    assert bins['count'].sum()==20
    assert 0<=diag['ece']<=1
