"""Trace the descending audio ridges in the specified public end-credit excerpt.

Requires ffmpeg, NumPy and SciPy. Decode just the one supplied local excerpt.
The fitted amplitude is a level in the soundtrack. It is not a room transfer
function or an estimate of modal gain.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage, optimize, signal

FS = 8192
HOP = 256
ORIGIN = 2241.0
VIDEO = "https://www.youtube.com/watch?v=RfHdbyUdVMA&t=2241s"
DANLEY = "https://www.prosoundweb.com/the-great-pyramid-early-reflections-ancient-echoes/2/"
SETUP = "https://www.youtube.com/watch?v=5sy1OEsm7io&t=723s"
CHAT = "https://web.archive.org/web/20080322224247/http://www.prosoundweb.com:80/studyhall/chat_transcripts/danley.shtml"
FILM_ACCOUNT = "https://web.archive.org/web/19981207033939/http://www.lauralee.com:80/said.htm"
CASES = {
    "A": {"fit_s":[7,33],"probe_s":[6,35.4],"ref_s":7,"coarse_hz":[240,259],
          "coarse_slope":[-9,-5],"maxima_s":[8.97,12.56,14.9,19.65,21.02,24.25,26.65,28.12,29.36,32.56]},
    "B": {"fit_s":[36.5,47],"probe_s":[35.5,50.5],"ref_s":36.5,"coarse_hz":[69,86],
          "coarse_slope":[-5.5,-2],"maxima_s":[37.46,38.66,39.56,40.84,43.84,44.55,46.69]},
}


def decode(path):
    args = ["ffmpeg","-v","error","-threads","1","-i",str(path),
            "-map","0:a:0","-ac","2","-ar",str(FS),"-f","f32le","-"]
    return np.frombuffer(subprocess.check_output(args),np.float32).reshape(-1,2).astype(float)


def suppress_hum(x):
    for h in range(1,15):
        b,a = signal.iirnotch(60*h,95*h,FS)
        x = signal.filtfilt(b,a,x)
    return x


def spectrum(x):
    return signal.stft(x,FS,nperseg=4096,noverlap=3840,nfft=16384,boundary=None,padded=False)


def background(freq,t,z):
    tail = abs(z[:,(t>=52)&(t<=70.5)])
    first = abs(z[:,(t>=5.75)&(t<=6.25)])
    median = np.median(tail,axis=1)
    floor = np.maximum(median,ndimage.median_filter(median,13))
    return floor,first,tail


def coarse_fit(q,t,case,harmonics):
    keep = (t>=case["fit_s"][0])&(t<=case["fit_s"][1])
    th = (t[keep]-case["ref_s"])[None,:]
    h = np.asarray(harmonics)[:,None]
    idx = np.repeat(np.where(keep)[0][None,:],len(h),axis=0)

    def loss(x):
        rows = (x[0]+th*x[1])*h*2  # STFT bins 0.5 Hz apart.
        z = ndimage.map_coordinates(q,[rows,idx],order=1,prefilter=False)
        return -float(np.sum(z*h**-.75))

    scan = [(a,b) for a in range(*case["coarse_hz"],2)
            for b in np.arange(*case["coarse_slope"],.25)]
    seeds = sorted(scan,key=loss)[:6]
    opt = min((optimize.minimize(loss,[a,b],method="Nelder-Mead",options={"maxiter":160})
               for a,b in seeds),key=lambda r:r.fun)
    return opt.x


def phasor(x,linear,ref,h,width):
    # Match the local slope before measuring phase. This avoids mistaking
    # a stationary peak left behind by the sweep for the next input frequency.
    u = np.arange(len(x))/FS-ref
    f0,b = linear
    phase = 2*np.pi*h*(f0*u+.5*b*u*u)
    n = round(width*FS)//2*2+1
    win = signal.windows.hann(n)
    z = signal.oaconvolve(x*np.exp(-1j*phase),win/win.sum(),mode="same")[::HOP]
    residual = np.angle(z[2:]*z[:-2].conj())/(4*np.pi*HOP/FS*h)
    time = u[::HOP][1:-1]+ref
    model = f0+b*(time-ref)
    return time,model+residual,2*abs(z[1:-1]),model


def track(x,f,floor,linear,case,h,width=.5):
    t,hz,amp,model = phasor(x,linear,case["ref_s"],h,width)
    # Median local end-background reference. This is a repeatable spectral
    # excess, not a statistical confidence calculated from samples.
    snr = 20*np.log10(np.maximum(amp,1e-12)/
                      np.maximum(2*np.interp(h*hz,f,floor),1e-12))
    valid = (snr>=12)&(abs(hz-model)<=2.0)
    return t,hz,amp,snr,valid


def fit_error(time,freq):
    # Fit the same time stamps under each shape. Model fit residuals are
    # descriptive and are larger than true instrumental frequency uncertainty.
    u = time-time.mean()
    c1 = np.polyfit(u,freq,1)
    c2 = np.polyfit(u,freq,2)
    c_log = np.polyfit(u,np.log(freq),1)
    rms = lambda r: float(np.sqrt(np.mean(r*r)))
    return {
        "n_observations":len(time),
        "linear_slope_hz_per_s":float(c1[0]),
        "linear_rms_hz":rms(freq-np.polyval(c1,u)),
        "quadratic_curvature_hz_per_s2":float(2*c2[0]),
        "quadratic_rms_hz":rms(freq-np.polyval(c2,u)),
        "logarithmic_rms_hz":rms(freq-np.exp(np.polyval(c_log,u))),
        "linear_intercept_at_mean_clip_time_hz":float(c1[1]),
        "mean_clip_time_s":float(time.mean()),
    }


def intervals(t,good,min_s=.15):
    mask = np.r_[False,good,False]
    start = np.flatnonzero(~mask[:-1]&mask[1:])
    stop = np.flatnonzero(mask[:-1]&~mask[1:])-1
    return [[round(float(t[a]),5),round(float(t[b]),5)]
            for a,b in zip(start,stop) if t[b]-t[a]>=min_s]


def maxima(x,f,floor,linear,case):
    entries = []
    ranks = []
    for win in (.35,.5,.75):
        t,hz,amp,excess,valid = track(x,f,floor,linear,case,1,win)
        smooth = ndimage.gaussian_filter1d(20*np.log10(np.maximum(amp,1e-10)),4)
        peaks = signal.find_peaks(smooth)[0]
        prominences = signal.peak_prominences(smooth,peaks,wlen=39)[0]
        ranks.append((t,hz,smooth,excess,valid,peaks,prominences))
    for guess in case["maxima_s"]:
        found = []
        for t,hz,env,snr,valid,peaks,prominences in ranks:
            k = np.flatnonzero((abs(t[peaks]-guess)<=.18)&valid[peaks])
            if len(k):
                j = k[np.argmax(env[peaks[k]])]
                q = peaks[j]
                found.append([float(t[q]),float(hz[q]),float(env[q]),float(snr[q]),float(prominences[j])])
        if len(found)<3:
            continue
        p = np.array(found)
        entries.append({
            "clip_time_s":round(float(np.median(p[:,0])),4),
            "source_time_s":round(ORIGIN+float(np.median(p[:,0])),4),
            "tracked_hz":round(float(np.median(p[:,1])),3),
            "tracked_hz_pick_envelope":np.round([p[:,1].min()-.15,p[:,1].max()+.15],3).tolist(),
            "clip_time_pick_envelope_s":np.round([p[:,0].min()-.08,p[:,0].max()+.08],4).tolist(),
            "smoothed_peak_dBFS_by_window":p[:,2].round(3).tolist(),
            "end_background_excess_dB_by_window":p[:,3].round(3).tolist(),
            "prominence_dB_in_plus_minus_0p59s_by_window":p[:,4].round(3).tolist(),
        })
    return entries


def precise_track(x,f,floor,linear,case):
    tracks = [track(x,f,floor,linear,case,h) for h in (1,2,3,4)]
    t = tracks[0][0]
    hz = np.stack([q[1] for q in tracks])
    amp = np.stack([q[2] for q in tracks])
    snr = np.stack([q[3] for q in tracks])
    valid = np.stack([q[4] for q in tracks])
    region = (t>=case["probe_s"][0])&(t<=case["probe_s"][1])
    # Lag ambiguity cannot move a cross-validated point to an unrelated
    # tone. Require the fundamental and at least one harmonic to agree.
    agree = valid[1:] & (abs(hz[1:]-hz[0])<=.8)
    confident = valid[0]&agree.any(0)&region
    any_support = valid.any(0)&region
    both_higher = region & valid[2]&valid[3]&(abs(hz[2]-hz[3])<=.6)
    each = {}
    for i in range(len(tracks)):
        use = valid[i] & (t>=case["fit_s"][0])&(t<=case["fit_s"][1])
        use &= (np.arange(len(t))%8==0)
        each[str(i+1)] = fit_error(t[use],hz[i,use]) if use.sum()>5 else None

    refined_h = (0,1,2)  # Avoid isolated fourth-harmonic noise in the pooled fit.
    median = np.full(len(t),np.nan)
    for j in np.flatnonzero(region):
        keep = [i for i in refined_h if valid[i,j]]
        if keep: median[j] = np.median(hz[keep,j])
    inside = (t>=case["fit_s"][0])&(t<=case["fit_s"][1])&(np.arange(len(t))%8==0)
    ref = inside & confident
    pooled = fit_error(t[ref],median[ref])

    def points(mask):
        k=np.flatnonzero(mask)
        endpoints = [round(float(t[k[0]]),5),round(float(t[k[-1]]),5)]
        return {"clip_s":endpoints,"original_s":[round(ORIGIN+p,5) for p in endpoints],
                "tracked_hz":[round(float(median[k[0]]),4),round(float(median[k[-1]]),4)]}

    rows = []
    for j in np.flatnonzero(region & (np.arange(len(t))%8==0)):
        rows.append([round(float(t[j]),4),
                     *[round(float(hz[i,j]),3) if valid[i,j] else None for i in range(4)],
                     *[round(float(snr[i,j]),2) for i in range(4)],
                     *[round(float(20*np.log10(max(amp[i,j],1e-12))),2) for i in range(4)],
                     bool(confident[j])])
    return {"columns":["clip_s","h1_hz","h2_div2_hz","h3_div3_hz","h4_div4_hz",
                       "h1_background_excess_dB","h2_background_excess_dB",
                       "h3_background_excess_dB","h4_background_excess_dB",
                       "h1_dBFS","h2_dBFS","h3_dBFS","h4_dBFS","fundamental_plus_harmonic_agrees"],
            "quarter_second_track":rows,"per_harmonic_fit":each,"pooled_fit":pooled,
            "fundamental_plus_harmonic_envelope":points(confident),
            "same_criterion_intervals_s":intervals(t,confident),
            "any_harmonic_track_interval_s":intervals(t,any_support),
            "third_and_fourth_only_interval_s":intervals(t,both_higher & ~valid[0],.07),
            "envelope_peaks":maxima(x,f,floor,linear,case)}


def held_tone_continuity(x):
    entries = []
    for target in (60,120,72):
        t,hz,amp,_ = phasor(x,[target,0],0,1,.65)
        k = (t>=33.75)&(t<=36.25)&(np.arange(len(t))%8==7)
        entries.append({"target_hz":target, "clip_s":t[k].tolist(),
                        "phase_rate_hz":hz[k].round(4).tolist(),
                        "amplitude_dBFS":(20*np.log10(amp[k])).round(3).tolist()})
    return entries


def rate_sensitivity(inputs,floors,case,linear):
    estimates = []
    for name,x in inputs.items():
        f,floor = floors[name]
        for width in (.35,.5,.75):
            t,fh,_,_,use = track(x,f,floor,linear,case,3,width)
            use &= ((t>=case["fit_s"][0]) & (t<=case["fit_s"][1])
                    & (np.arange(len(t))%8==0))
            fit = fit_error(t[use],fh[use])
            estimates.append({"input":name,"hann_window_s":width,
                              "linear_slope_hz_per_s":round(fit["linear_slope_hz_per_s"],5),
                              "linear_rms_hz":round(fit["linear_rms_hz"],5),
                              "n_observations":fit["n_observations"]})
    return estimates


def raw_peak_checks(f,t,z,tracks):
    # A standalone FFT check on candidate late harmonics. In particular, a
    # phase fitter can be fooled while passing a strong stationary 60-n line.
    checks = []
    for name,stamps in [("A",[33.5,34,35.5,35.75,36]),("B",[47.5,48.25,48.75,49,49.5,50,50.5,51])]:
        case = CASES[name]
        a,b = tracks[name]["coarse_STFT_at_ref_f0_and_rate"]["1+2+3"]
        for stamp in stamps:
            row = int(np.argmin(abs(t-stamp)))
            pred = float(a+b*(t[row]-case["ref_s"]))
            amp = abs(z[:,row])
            peaks = signal.find_peaks(amp)[0]
            data = {}
            for h in range(1,7):
                near = peaks[abs(f[peaks]/h-pred)<=2.1]
                if not len(near):
                    continue
                ix = near[np.argmax(amp[near])]
                data[str(h)] = {"actual_hz":float(f[ix]),"divided_by_h":round(float(f[ix]/h),4),
                                "peak_dBFS":round(float(20*np.log10(2*amp[ix])),3)}
            checks.append({"apparent_ridge":name,"clip_s":float(t[row]),
                           "linear_prediction_hz":round(pred,4),"raw_local_peaks":data})
    return checks


def source_rate_comparison(tracks):
    input_rate = 1.1
    estimates = {}
    for name,record in tracks.items():
        fit = record["tracking"]["pooled_fit"]
        observed = -fit["linear_slope_hz_per_s"]
        multiplier = observed/input_rate
        speed = multiplier**.5
        edges = np.array(record["tracking"]["fundamental_plus_harmonic_envelope"]["tracked_hz"])
        estimates[name] = {"observed_rate_magnitude_hz_per_s":observed,
                           "constant_pure_resampling_speed_ratio":speed,
                           "pure_resampling_mapped_observed_edges_hz":(edges/speed).round(3).tolist(),
                           "pitch_preserving_speed_ratio_or_pitch_only_ratio":multiplier,
                           "pitch_only_mapped_observed_edges_hz":(edges/multiplier).round(3).tolist()}
    a,b = [tracks[n]["tracking"]["fundamental_plus_harmonic_envelope"] for n in ("A","B")]
    fa = tracks["A"]["tracking"]["pooled_fit"]
    pred = fa["linear_intercept_at_mean_clip_time_hz"] + fa["linear_slope_hz_per_s"]*(
        b["clip_s"][0]-fa["mean_clip_time_s"])
    gain_at_200 = a["tracked_hz"][0]/200
    return {
        "hypothesis": "Both ridges are edited from a 1.1 Hz/s linear original. The printed 1.1 Hz/s is local evidence near 90 Hz. Extrapolation is a conditional calculation.",
        "input_slope_assumption_hz_per_s":input_rate,"per_ridge_inversions":estimates,
        "landmark_assumption": {"A_first_detected_sample_equals_original_200_hz":
             {"pure_speed_ratio":gain_at_200,"conditional_pure_speed_output_rate_hz_per_s":input_rate*gain_at_200**2}},
        "cross_validated_detection_gap_s":round(b["clip_s"][0]-a["clip_s"][1],5),
        "difference_from_A_last_to_B_first_positive_hz":round(b["tracked_hz"][0]-a["tracked_hz"][1],4),
        "A_linear_prediction_at_first_B_hz":round(pred,4),
        "B_departure_from_extended_A_hz":round(b["tracked_hz"][0]-pred,4),
        "constant_edit_equations": [
            "Under pure time resampling with source-time speed r, f_obs(t)=r f_source(r t). Slope magnitude scales by r^2.",
            "With independent total pitch multiplier q and time compression r, f_obs(t)=q f_source(r t). Slope scales by q r.",
            "A fixed additive frequency shift preserves linear slope. A fixed additive shift applied to a whole harmonic series also fails to preserve integral spacing."
        ],
        "interpretation": [
            "One global constant resampling or pitch correction cannot map both ridges to a single constant 1.1 Hz/s sweep.",
            "The 7 Hz frequency reversal across the detection gap rules out any continuously nonincreasing observed instantaneous frequency connecting both measured endpoints. The missing path is unobserved.",
            "A continuous source replayed at variable speed can in principle regain observed pitch. For pure resampling f_obs(t)=tau_prime(t) f_source(tau(t)) and the derivative has both velocity-squared and acceleration terms. The archive supplies no synchronized drive channel to identify tau.",
            "Separate sweeps, edits of different passages, or an original stimulus with rate changes remain possible. The linear-versus-quadratic/log fit uses a track initially selected from a linear search, so it does not exhaust nonlinear alternatives.",
            "Danley describes 50 Hz power on location, but the 60 Hz family persists through the gap and the off-sweep sections. Which production element carries which hum is unknown."
        ]}


def static_tail(x,band,target,start,stop):
    # Independent from the chirp estimate. Search a narrow constant-tone
    # fit on a known quiet part of the ridge, then track clean ringing.
    f0,f1=band
    y=x[round(start*FS):round(stop*FS)]
    t=np.arange(len(y))/FS
    w=signal.windows.hann(len(y),sym=False)
    terms=lambda f:abs(np.sum(y*w*np.exp(-2j*np.pi*f*t)))/w.sum()
    f_best = optimize.minimize_scalar(lambda f:-terms(f),bounds=(f0,f1),method="bounded").x
    ref_checks=[]
    for l,u in [(5.75,6.25),(52,54),(61,63),(67,69)]:
        v=x[round(l*FS):round(u*FS)]
        s=np.arange(len(v))/FS
        h=signal.windows.hann(len(v),sym=False)
        amp=2*abs(np.sum(h*v*np.exp(-2j*np.pi*f_best*s)))/h.sum()
        ref_checks.append(round(float(20*np.log10(max(amp,1e-12))),4))
    return {"searched_hz":band,"clip_window_s":[start,stop],"constant_fit_peak_hz":float(f_best),
            "target_note":target,"peak_dBFS":float(20*np.log10(2*terms(f_best))),
            "start_and_end_off_sweep_dBFS":ref_checks,
            "band_warning":"A persistent recorded tone can be reverberation, artwork, or background. The crest on a short window is not a calibrated modal estimate."}


def main(path):
    a=decode(path)
    x=a.mean(-1)
    cleaned=suppress_hum(x)
    f,t,z=spectrum(cleaned)
    floor,_,_=background(f,t,z)
    q=np.clip(20*np.log10(np.maximum(abs(z),1e-10)/np.maximum(floor[:,None],1e-10)),0,30)
    raw_f,raw_t,raw_z=spectrum(x)
    raw_floor,pre,post=background(raw_f,raw_t,raw_z)
    bg=[]
    for frequency in (30,50,60,72,95.5,120,180,240,300):
        i=np.argmin(abs(raw_f-frequency))
        bg.append({"hz":frequency,"pre_dBFS":float(20*np.log10(2*np.median(pre[i]))),
                   "post_dBFS":float(20*np.log10(2*np.median(post[i])))})
    out={}
    for k,case in CASES.items():
        linear={"+".join(map(str,h)):coarse_fit(q,t,case,h).tolist()
                for h in ((1,),(2,),(3,),(1,2,3))}
        out[k]={"coarse_config":case,"coarse_STFT_at_ref_f0_and_rate":linear,
                "tracking":precise_track(cleaned,f,floor,linear["1+2+3"],case),
                "third_harmonic_rate_sensitivity":rate_sensitivity(
                    {"raw":x,"notched":cleaned},{"raw":(raw_f,raw_floor),"notched":(f,floor)},
                    case,linear["1+2+3"])}
    with path.open("rb") as h:
        sha=hashlib.file_digest(h,"sha256").hexdigest()
    return {"source":VIDEO,"source_start_s":ORIGIN,"bytes_sha256":sha,"decoded_duration_s":len(a)/FS,
            "decoded_sample_rate_hz":FS,"channel_correlation":float(np.corrcoef(a.T)[0,1]),
            "reproduction": "Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and VECLIB_MAXIMUM_THREADS=1. Run python sweep_audit.py RfHdbyUdVMA-2241-live.webm --out evidence.json.",
            "methods":{"coarse":"End-background weighted Hann STFT. Search linear frequency trajectories independently at h=1,2,3 and in combination.",
                       "fine":"Complex demodulation with the predicted quadratic phase. Hann moving average and centered phase difference. Fix fit windows before estimating per-harmonic linear, quadratic and log trajectories.",
                       "background":"Exclude speech before 5.75 s and use 5.75-6.25 and 52-70.5 s as off-sweep controls. Reference uses end-band median, after fixed 60-Hz harmonics are notched. Confidence requires >12 dB excess and fundamental-harmonic agreement within 0.8 Hz. The background is not Gaussian white noise.",
                       "levels":"Peak sinusoid amplitude relative to full-scale PCM. Low excess or flagged harmonics make the displayed amplitude unreliable. Selected envelope crests were picked in exploratory inspection, then checked with .35, .50 and .75 s windows. Pick envelopes are sensitivity ranges, not statistical confidence limits. No calibration to SPL."},
            "background_measurements":bg,"tracks":out,
            "raw_STFT_boundary_controls":raw_peak_checks(raw_f,raw_t,raw_z,out),
            "raw_background_and_ring_during_gap":held_tone_continuity(x),
            "constant_component_checks":[static_tail(cleaned,[93,98],"After the first sweep has fallen below this tone.",30.05,31.2),
                                         static_tail(cleaned,[68,74],"In the gap between the two most credible ridges.",34.2,35.45)],
            "source_rate_comparison":source_rate_comparison(out),
            "reference_evidence":[
                {"url":DANLEY,"printed_source":"Tom Danley, Live Sound International, July/August 2000. Section Complimentary Slopes.",
                 "statement":"TEF 12, B&K microphone and main woofer. Source and mic at opposite walls. First loud test sought 200 to 10 Hz. It swept at 1.1 Hz/s around the reported 90 Hz response. He stopped near 30 Hz, and separately describes a later tunnel setup. On-location lighting used 240 V 50 Hz mains."},
                {"url":SETUP,"source_interval_s":[723,775],"statement":"Ulrike Granögger describes Danley's 1996 TEF setup with two speakers and an omnidirectional mic. This account does not identify a title sequence signal or a replay factor."},
                {"url":CHAT,"statement":"Danley recalls ordinary room modes, a separate low-frequency signal present without drive, and some frequencies suggestive of F sharp. The recollection gives no timebase for the credits."},
                {"url":FILM_ACCOUNT,"statement":"Film producer Boris Said's account mentions 16 to 0.5 Hz under no-drive conditions. That hypothesis and its bands concern different observations."}
            ],
            "limits":[
                "Quote no absolute original in-room frequency from these observed audio frequencies alone.",
                "A change of the 60 Hz noise phase or level is not a synchronized event marker for the excitation. Spectral detection intervals are not edit boundaries.",
                "A clean fundamental and three higher ridges trace the main passages. Raw stationary lines near 60, 72, 120 Hz and their multiples limit late and low-frequency inferences. A small 28 Hz candidate near 48.25 s is corroborated weakly by higher bands. Sub-25 Hz paths are especially vulnerable to divided fixed harmonics.",
                "Envelope maxima and held tone tails can include speaker response, the room, nonlinear distortion, film mixing and mastering, as well as compression and noise. The supplied credit excerpt lacks a reference microphone, drive waveform, playback log, gain calibration and unedited timebase."
            ]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(main(a.clip),indent=2,ensure_ascii=False,allow_nan=False)+"\n")
