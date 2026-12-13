"""Count what a scalar displacement history can identify. Check separately for narrow lines.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7667021360
"""
from motion_io import (np,ROOT,PLAN,read,metric,unpack,inject,win,filehash,DAYS,CENTERS,
                       data,ArgumentParser,Path,INJECT_PHASE,perturbation,json)
import high

DEF=ROOT/'spoken_bands.json'
SPEC=read(DEF)


def capacity():
    # a Fourier family inside the band is enough. Use one extra mean interval to avoid a repeated end time.
    out={}
    for key,z in read(ROOT/'timing.json')['inputs'].items():
        n=z['valid']
        T=z['duration_s']*n/(n-1)
        q=[]
        for b in SPEC['all_hz']:
            cols=1+2*int(np.floor(b*T))
            assert cols>n
            q.append(dict(hz=b,real_coefficients=cols,free_at_least=cols-n,fraction_unresolved=1-n/cols))
        out[key]=dict(source=z['url'],slots=z['count'],samples=n,T_s=T,duration_s=z['duration_s'],
                 smallest_product_degree=(n+1)//2,product_band_hz=((n+1)//2)/T,
                 grid_spacing_Hz=1/T,frequencies=q)
    return out


def lines(work,day):
    t,z,k,source=data(work,day)
    prior=read(ROOT/'high-results.json')['records'][day]
    assert prior['input']['series']==source['series'] and prior['input']['time']==source['time']
    assert (ROOT/'spoken_bands.json').is_file()
    nf=len(SPEC['all_hz'])
    high.CENTRAL=np.array(SPEC['all_hz'])
    high.F=(high.CENTRAL[:,None]+high.OFF).ravel()
    # Measured plus explicitly marked controls, generated in one copy. Keep the original measured columns at the front.
    y=np.empty((len(t),len(z[0])+8*2*(len(SPEC['new_hz'])+1)),dtype=np.complex64)
    y[:,:z.shape[1]]=z
    offset=z.shape[1]
    holder={}
    ref=z[:,CENTERS]
    levels=np.median(abs(ref),axis=0).astype(float)
    for db in (0,20):
        for hz in [0,*SPEC['new_hz']]:
            signal=.1*np.sin(2*np.pi*t*hz+INJECT_PHASE) if hz else 0.*t
            extra=levels[None,:]*10**(db/20)*np.exp(1j*k*signal[:,None])
            y[:,offset:offset+len(CENTERS)]=ref+extra
            holder[db,hz]=offset
            offset+=len(CENTERS)
    assert offset==y.shape[1]
    q,d,qa=high.effects(t,y)
    amp=np.linalg.norm(q.real,axis=-1)
    phase=np.linalg.norm(q.imag,axis=-1)
    def test(i,a,j):
        near=phase[i,0,a+1:a+33]
        p=phase[i,0,j]
        neighbor=int(np.sum(near<p))
        around=int(np.sum(phase[i,1:,j]<p))
        passed=bool(p>amp[i,0,j] and neighbor>=31 and around==16 and d[i,0,j]>=.8)
        return dict(phase_rad=p,amplitude=amp[i,0,j],split_cos=d[i,0,j],detune_wins=around,
                    neighbor_wins=neighbor,all_gates=passed)
    rows=[]
    known=0
    error=0.
    direct=np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)])
    for i,hz in enumerate(SPEC['all_hz']):
        for b,(name,a) in enumerate(zip(PLAN['sites'],CENTERS)):
            x=test(i,a,a)
            row=dict(site=name,hz=hz,observed=x)
            if hz not in SPEC['new_hz']:
                old=prior['groups'][name]['tests'][str(hz)]
                for field,value in x.items():
                    err=abs(float(old[field])-float(value))
                    error=max(error,err)
                    assert err<=1.e-8,(name,hz,field,value,old[field])
                known+=1
            else:
                trials=[]
                for db in (0,20):
                    j=holder[db,hz]+b
                    blank=holder[db,0]+b
                    c=metric(q[i,0,j].imag,direct)
                    sa=test(i,a,j)
                    probe=perturbation(phase[i,0,j]/k,phase[i,0,blank]/k,dict(db=db,mm=.1,hz=hz),c>=.8)
                    probe.update(with_point=sa,without_motion=test(i,a,blank),direction=c,full_rule=sa['all_gates'],blank_full_rule=test(i,a,blank)['all_gates'])
                    trials.append(probe)
                row['positive']=trials
            rows.append(row)
    matches=[(r['site'],r['hz']) for r in rows if r['observed']['all_gates']]
    print(day,known,error,matches,flush=True)
    return dict(source=source,checks=qa,earlier_rows=known,earlier_max_error=error,sites=rows,
                matches=matches)


def run(work,out):
    report=dict(plan=filehash(DEF),time_capacity=capacity(),pilot=filehash(ROOT/'timing.json'),
       proof='Take period T as listed. A real Fourier polynomial up to B has 1+2 floor(B T) real coefficients. At most one independent scalar per valid pulse. A witness is the product of sin(pi (t-t_j)/T) for all valid pulse times, repeating the first factor if the count is odd. Its even factor count makes it periodic with degree equal to half this count. It is not identically zero. Any scaled copy vanishes at every sample. This proof covers an arbitrary trace under stop and go, not a few tones or within-pulse motion.',
       distinction='The interviews give frequency limits. The tests at those limits check sensitivity only, not a prediction of strong tones in the recorded area.',
       days={day:lines(work,day) for day in DAYS})
    x,y=[set(r['matches']) for r in report['days'].values()]
    report['both']=sorted(x&y)
    counters={}
    for db in (0,20):
        tests=[p for r in report['days'].values() for t in r['sites'] for p in t.get('positive',[]) if p['level_db']==db]
        assert len(tests)==48
        counters[db]=dict(total=len(tests),**{k:sum(int(a[k]) for a in tests) for k in ('recovered','full_rule','blank_full_rule')})
    report['controls']=counters
    print(report['both'],counters)
    out.write_text(json.dumps(report,indent=2,default=unpack,allow_nan=False)+'\n')
    print(filehash(out))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.work,a.out)

