"""Correction to two readings of IEEE Access Table 3. Keep the first run and its hashes.

Source: https://doi.org/10.1109/ACCESS.2026.3652346, p. 6053,
https://iris.unitn.it/bitstream/11572/491650/1/PhD_thesis_IRIS_def.pdf#page=136
Use the column direction relative to platform velocity only as a diagnostic.
"""
# fix data transcription only. The original choice of window construction does not use the duration column.
from spot import Path, np, config, read, dump, sha, digitize, argparse, compare, hard, pulses, shifts, meta
from marker_peaks import peak
from xml.etree import ElementTree as ET
from itertools import product

def direction(xml,t):
    root=ET.fromstring(xml)
    for el in root.iter():el.tag=el.tag.split('}')[-1]
    def v(axis):
        co=root.find('Position/ARPPoly/'+axis)
        return sum(int(z.attrib['exponent1'])*float(z.text)*t**(int(z.attrib['exponent1'])-1) for z in co)
    vel=np.array([v(c) for c in 'XYZ'])
    col=np.array([float(root.findtext('Grid/Col/UVectECF/'+c)) for c in 'XYZ'])
    return float(vel@col/np.linalg.norm(vel))

def run(d,pdf):
    plan,settings,cases=config(d)
    old=read(d/'spot_transfer.json')
    key=read(d/'spot_selection.json')['selected']
    assert old['selected']==key=='symmetric/overlap/upper/amplitude/linear/quadratic/minus'
    assert settings[4]['patch_az_width_px']==71 and settings[9]['window_duration_s']==.16
    settings[4]['patch_az_width_px']=51
    settings[9]['window_duration_s']=.17
    records={}
    for i,q in settings.items():
        path=d/f'spot{i}.npy'
        assert sha(path.read_bytes())==read(d/f'spot{i}_input.json')['hash']
        x=np.load(path,allow_pickle=False).astype('complex128')
        xml=(d/f't{i}.xml').read_bytes()
        assert sha(xml)==cases[i]['xml_sha256']
        z=meta(xml)
        cosine=direction(xml,(z['ImageFormation/TStartProc']+z['ImageFormation/TEndProc'])/2)
        t,v=digitize(pdf,q)
        p,width=pulses(x,z,q,t,'overlap','symmetric')
        dx=shifts(p,len(p)//2,'linear')[1]
        a=-(dx-dx.mean())*1000*z['Grid/Col/SS']*q['speed_km_s']/q['range_km']
        scores=compare(a,v)
        prior=old if i in plan['transfer'] else read(d/'spot_selection.json')
        before=prior['tests'][str(i)]
        if i!=4:np.testing.assert_allclose(a,before['predicted'],atol=1e-10,rtol=1e-10)
        f=np.arange(10,int(.5/np.diff(t).mean()*100)+1)/100
        shiftscores=[]
        for h,rev in product(range(-3,4),(False,True)):
            r=a[::-1] if rev else a
            shiftscores.append((float(np.corrcoef(v[max(0,h):len(v)+min(0,h)],r[max(0,-h):len(r)-max(0,h)])[0,1]),h,rev))
        records[i]=dict(**scores,n=len(v),patch_width=q['patch_az_width_px'],window_s=q['window_duration_s'],
                        bins=width,prior_r=before['r'],published_hz=peak(t,v,f)['hz'],computed_hz=peak(t,a,f)['hz'],
                        max_absolute_r_with_lag_and_reversal=max(abs(u[0]) for u in shiftscores),
                        dot_column_velocity=cosine,along_track_sign_check=compare(a*np.sign(cosine),v),predicted=a)
        print(i,round(scores['r'],4),records[i]['computed_hz'],round(scores['error'],4),round(cosine,4))
    tests=plan['transfer']
    return dict(paper='https://doi.org/10.1109/ACCESS.2026.3652346',table=3,
                supersedes=sha((d/'spot_transfer.json').read_bytes()),training=sha((d/'spot_selection.json').read_bytes()),
                corrections=['Test 4: azimuth patch width was 71, use 51. The subaperture count remains 71.',
                'Test 9: use 0.17 s from Table 3. The 0.16 is spectral resolution in Hz. The chosen overlap-based mode ignores this field.'],
                choice=key,corrected=hard([records[i] for i in tests]),
                sign_sensitivity=hard([records[i]['along_track_sign_check'] for i in tests]),tests=records)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args()
    result=run(a.folder,a.pdf)
    dump(a.folder/'spot_erratum.json',result)
    print(result['corrected'],sha((a.folder/'spot_erratum.json').read_bytes()))

