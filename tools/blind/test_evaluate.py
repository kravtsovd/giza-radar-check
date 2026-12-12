"""Boundary checks. These identities do not use field labels or forecasts."""
import numpy as np
from evaluate import numbers, shuffles, outcome, rank_against, median_other, concordance

def test_score_contract():
    z=np.arange(.25,51,.25)
    g=np.arange(len(z))%3
    p=list(z)
    p[99]=None
    p[-1]=50
    m,x,ok=numbers(p,z,g)
    assert m['n']==len(z) and not ok[99] and x[99]==25.
    assert m['hits']['1']==m['hits']['3']==m['hits']['5']==len(z)-1
    assert np.isclose(m['mae_m'],(z[-1]-50)/len(z))
    assert all(median_other(z,g)[i]==np.median(z[g!=g[i]]) for i in range(len(z)))
    assert concordance(z,z,g)['proportion_half_tie']==1
    assert concordance(-z,z,g)['proportion_half_tie']==0
    assert concordance(z*0,z,g)['proportion_half_tie']==.5

def test_shuffle_contract():
    z=np.arange(1,8)
    g=z%3
    a,b=shuffles(z,g,25)
    assert (np.sort(a,axis=1)==z).all()
    assert (np.sort(b,axis=1)==z).all()
    assert (b%3==g).all() and not (a%3==g).all()
    assert np.array_equal(a,shuffles(z,g,25)[0])
    assert np.array_equal(b,shuffles(z,g,25)[1])
    assert rank_against(z*0,z,b)['fraction_add_one']==1
    assert rank_against(z,z,np.tile(z[::-1],(25,1)))['fraction_add_one']==1/26

def test_decision_contract():
    m={'mae_m':.8,'pooled':{'fraction_add_one':.0499},'hits':{'3':5}}
    assert outcome(10,3,m,1,8,True)['status']=='pass'
    assert outcome(10,3,m,1,7,True)['status']=='inconclusive'
    assert outcome(10,3,m,1,10,False)['status']=='inconclusive'
    assert outcome(10,2,m,1,8,True)['status']=='exploratory'
    assert outcome(7,3,m,1,6,True)['status']=='exploratory'
    assert outcome(10,3,m,.9999,8,True)['status']=='fail'
    m['pooled']['fraction_add_one']=.05
    assert outcome(10,3,m,1,8,True)['status']=='fail'
    m['pooled']['fraction_add_one']=.01
    m['hits']['3']=4
    assert outcome(10,3,m,1,8,True)['status']=='fail'

if __name__=='__main__':
    test_score_contract()
    test_shuffle_contract()
    test_decision_contract()
    print('Metric, permutation and eligibility boundary identities passed.')

