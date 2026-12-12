"""Test arithmetic edge conditions only. No radar outcomes are used."""
from score_plan import DATES,interpretation

def test_eligibility():
    def flags(ok):
        return dict(passed=ok,by_date={d:dict(passed=ok) for d in DATES})
    assert interpretation({},DATES)['status']=='sensitivity_only'
    for bit in [True,False]:
        a=dict(primary=flags(bit),injection={'3':flags(True)})
        assert interpretation(a,DATES[:-1])['status']=='inconclusive'
        assert interpretation(a,DATES)['status']==('pass' if bit else 'fail')
        for d in DATES:
            b=flags(True)
            b['by_date'][d]['passed']=False
            a['injection']['3']=b
            assert interpretation(a,DATES)['status']=='inconclusive'

if __name__=='__main__':
    test_eligibility()
    print('Primary status requires every product and every software control.')

