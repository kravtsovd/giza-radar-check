"""Check which clock a frequency belongs to. No assumption about a missing CSG header.

Examples at 12.5 and 25 kHz test what would happen IF these model
parameters were actual sinusoidal motions measured at uniform pulse times.
The proof concerns pulse-centred samples only. A dedicated wideband model
with multiple pulse rates or intra-pulse dynamics has different data.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse, json
from math import floor, pi

CITES={
    'preprint':'https://arxiv.org/html/2208.00811#S3',
    'paper':'https://www.mdpi.com/2072-4292/14/20/5231#table_body_display_remotesensing-14-05231-t001',
    'withdrawal':'https://www.mdpi.com/2072-4292/18/16/2679',
    'talk':'https://www.youtube.com/watch?v=2nBhs0ReAlo&t=7880s',
    'program':'https://www.asi.it/wp-content/uploads/2022/09/Programma-Atelier-Tecnologici-ASI_Earth_Technology_Expo2022_v3.pdf#page=8',
    'vesuvius':'https://www.mdpi.com/2072-4292/14/15/3828#table_body_display_remotesensing-14-03828-t001',
    'vesuvius_mode':'https://arxiv.org/html/2206.09200#S3',
    'instrument_clock':'https://www.asi.it/wp-content/uploads/2021/02/CSG-Mission-and-Products-Description_issue-A-1.pdf#page=146',
    'processing_band':'https://www.asi.it/wp-content/uploads/2021/02/CSG-Mission-and-Products-Description_issue-A-1.pdf#page=176',
    'image_lines':'https://www.asi.it/wp-content/uploads/2021/02/CSG-Mission-and-Products-Description_issue-A-1.pdf#page=185'
}
DEST=Path(__file__).with_suffix('.json')


def cadence(fs):
    # a whole number of extra cycles at every pulse is an exact ambiguity, even before the complex carrier phase is calculated.
    rows=[]
    for tone in (12500,25000):
        m=floor(tone/fs+F(1,2))
        other=tone-m*fs
        if not (-fs/2<=other<fs/2 and (tone-other)/fs==m):
            raise ValueError('alias arithmetic')
        count=int(15*fs)
        for n in (0,1,2,3,17,142,count-1):
            if ((tone-other)*n/fs)%1:
                raise ValueError('fractional cycles')
        rows.append(dict(tone_Hz=tone,alias_signed_Hz=float(other),whole_cycles_per_pulse=m))
    return dict(rate_Hz=float(fs),interval_ms=float(1000/fs),real_sinusoid_half_rate_Hz=float(fs/2),
                uniform_sample_examples=rows)


def calculate():
    # The 10 printed values accompany the 4 pi d / lambda interferometric example at 3993 s.
    shown=[.418,.837,1.256,1.675,2.094,2.513,2.932,3.351,3.769,4.188]
    predictions=[4*pi*n/1000/.03 for n in range(1,11)]
    if [floor(1000*x)/1000 for x in predictions]!=shown:
        raise ValueError('phase example')
    first=F(2000)
    second=1/F('0.00023')
    return dict(sources=CITES,tables=dict(
        Giza_preprint=dict(table=1,mode='Stripmap',duration_s=5,chirp_MHz=250,polarization=['HH'],prf_Hz=2000,prt_ms=.23),
        Giza_journal=dict(table=1,mode='Spotlight',duration_s=15,chirp_MHz=400,polarization=['HH','VV'],doppler_kHz=22,prf_Hz=2000,prt_ms=.23),
        Vesuvius=dict(table=1,date='2022-01-17',mode_text='Spotlight-2A',duration_s=14,chirp_MHz=450,polarization=['HH'],
                      doppler_table_kHz=22,doppler_text_kHz=22.5,prf_table_multiple=2,implied_rate_Hz=2*22000)),
        talk=dict(date='2022-10-07',start_s=7880,mode='CSG Spotlight 2A example',
                  low_example_Hz=.2,Doppler_band_kHz=[22,23],spoken_upper_estimate_kHz=[11,12],half_band_kHz=[11,11.5]),
        interferometry_slide=dict(second=3993,displacement_mm=list(range(1,11)),phase_rad=shown,
                 wavelength_m=.03,computed_rad=predictions,operation='truncate to three decimal places',
                 scope='A 3 cm radar wavelength for a line-of-sight illustration. No acoustic velocity or depth calibration enters.'),
        window_slide=dict(second=4257,axis_Hz=[0,2500],diagram='Overlapping looks move across the band. This diagram does not identify an acquisition.'),
        processing_slide=dict(second=4341,steps=['complex image','2D transform','two band-pass filters','two inverse transforms','pixel tracking','series','Fourier transform','map','tomographic filtering and depth mapping']),
        model=dict(speed_m_s=6000,selected_in_text_Hz=12500,preprint_divisor_Hz=12500,journal_divisor_Hz=25000,acoustic_wavelength_m=[6000/12500,6000/25000]),
        printed_product=float(first/second),consistent_with_one_uniform_clock=first==second,
        Giza_if_prf=cadence(first),Giza_if_prt=cadence(second),
        scope=['Frequency in the model may have been chosen. The examples do not turn it into an observation.',
          'A pulse rate and a pulse interval for the same uniform clock must multiply to one.',
          'Instrument sampling, processed look bandwidth, focused image line spacing and acoustic frequency are distinct.',
          'Different modes, several clocks, nonuniform pulses or a prior can resolve aliases. Their use needs evidence.',
          'No choice between the printed numbers is made. Original echo times and processing metadata are required.'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    res=calculate()
    if args.check:
        if json.loads(DEST.read_text())!=res:
            raise ValueError('changed clock or slide')
    else:
        DEST.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(res['printed_product'],res['Giza_if_prf']['uniform_sample_examples'],res['Giza_if_prt']['uniform_sample_examples'])


