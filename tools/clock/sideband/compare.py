"""Fixed first-order sideband check on the point response of independent_point.py.
https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683988345
Only the first upper-slope case was known when this follow-up was fixed.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

SOURCE='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683988345'
PIN='f1c9820a0006656db9f7601488c938ff3e7bd4fe594b98ca9b68a94ab065734d'


def analyze(source,root,partial=False):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==PIN
    rows=[]
    for scene in json.loads(source.read_bytes()):
        ystep=scene['SLC_geometry_spacing_m_az_rg'][0]
        for model in scene['models']:
            block=scene['block']
            pilot=block=='20240916_100000_image' and model['id']=='kh_disc'
            path=root/(block+'_point_'+model['id']+'.npz')
            if not path.is_file() and partial:continue
            meta=json.loads(path.with_suffix('.json').read_bytes())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
            with np.load(path,allow_pickle=False) as f:
                # columns refer to the uncropped range grid and may have gaps beyond the selected chip.
                data=f['images']
                cols=f['cols']
            y,x=model['rc']
            ix=np.searchsorted(cols,np.arange(x-16,x+16))
            assert np.array_equal(cols[ix],np.arange(x-16,x+16))
            assert data.shape[0]==3 and data.shape[1]>=scene['azimuth_fft_rows']
            band=abs(data[:,:scene['azimuth_fft_rows'],:].astype(complex)[:,:,ix])**2
            peak=band[0,y-12:y+12,:].sum()
            assert peak>0
            band/=peak
            def power(r):
                if r<12 or r+12>band.shape[1]:return None
                return band[:,r-12:r+12,:].sum(axis=(1,2)).tolist()
            observed=power(y)
            pred=[model['finite_patch_single_point_cuts'][str(v)]['idealized_24x32_isolated_point_power_vs_static'] for v in (0,1,10)]
            dist=model['first_sideband_azimuth_offset_m']
            sides=[]
            for sign in (-1,1):
                displacement=sign*dist/ystep
                positions=[round(y+displacement*q) for q in (.5,1,1.5)]
                powers=[power(p) for p in positions]
                s=dict(direction=sign,rows=positions,energy=powers,peak_error_m=None,passed=False)
                if powers[1] is not None:
                    loc=positions[1]-12
                    chip=band[2,loc:loc+24,:]
                    r=loc+np.unravel_index(chip.argmax(),chip.shape)[0]
                    s['peak_error_m']=float((r-y-displacement)*ystep)
                    s['peak_row']=int(r)
                if all(a is not None for a in powers):
                    off=.5*(powers[0][2]+powers[-1][2])
                    s['half_mean']=off
                    s['passed']=powers[1][2]>max(off,powers[1][0])
                sides.append(s)
            diff=max(abs(x-z) for x,z in zip(observed,pred))
            rows.append(dict(block=block,id=model['id'],pilot=pilot,radii_mm=[0,1,10],center_yx=[y,x],
                           center_power_ratio=observed,center_expected=pred,error_max=diff,center_ok=bool(diff<.005),
                           predicted_distance_m=dist,sidebands=sides,first_order_pass=all(k['passed'] for k in sides)))
    test=[r for r in rows if not r['pilot']]
    assert partial or (len(rows)==16 and len(test)==15)
    return dict(source=SOURCE,table_sha256=PIN,complete=len(rows)==16,
                normalization='Energy relative to stationary point in the central 24 by 32 window, before superposition.',
                test_cases=len(test),center_ok=sum(r['center_ok'] for r in test),
                sidebands_ok=sum(r['first_order_pass'] for r in test),records=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    a=parser.parse_args()
    print(json.dumps(analyze(a.table,a.work,a.partial),indent=2,allow_nan=False))

