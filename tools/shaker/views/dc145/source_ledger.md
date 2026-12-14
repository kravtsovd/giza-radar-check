# How to measure a Doppler centroid history

**Use adjacent azimuth samples within each focused subaperture.** First shift that subband to baseband. Multiply the current complex pixel by the conjugate of its predecessor. Average these products locally before taking their angle. Repeat across subapertures at the same image location.

The two sample intervals serve different purposes. One image sample sets the correlation lag. The time between subaperture centres sets the vibration frequency axis. Differencing a single pixel's phase between subapertures measures something else.

The 2026 paper uses the sequence to estimate frequency. It shows why the amplitude can be ambiguous. A strong line can also be a harmonic. The method alone cannot establish displacement, depth or the input to an unrelated inversion.

Checked 14 December 2026. The implementation below uses no shaker data.

<details>
<summary>What the speakers and authors actually specify</summary>

- [Biondi, Italian interview at 1 h 12 min 50 s](https://www.youtube.com/watch?v=UlNtCrDEAFs&t=4370s). The caption blocks at 4368-4415 s describe zero-Doppler focusing and an attempt to invert a centroid history. They give no formula for lag, sign, filtering or inversion.
- [Historical Giza article, pp. 5, 7 and 13, Fig. 9](https://www.mdpi.com/2072-4292/14/20/5231). The authors connect centroid anomalies to subpixel master/slave displacement tracking. The publisher marks this article retracted on 10 August 2026. Its role here is documentation of a claim.
- [Fiscante, Biondi et al., IGARSS 2022, PDF p. 2](https://strathprints.strath.ac.uk/82820/1/Fiscante_etal_IGARSS_2022_Towards_3D_synthetic_aperture_radar_echography.pdf#page=2). They describe pixel tracking, then a complex measurement vector and an inverse problem in Eqs. 2-5. They do not identify that vector with the real-valued estimator below.
- [Vattulainen et al., pp. 6048-6049, Eq. 6 and Fig. 6](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=7). SPOT matches patches in different images, estimates an azimuth offset and converts that offset to apparent radial velocity. Correlation of two patches has different inputs and output units from a one-lag phase estimate.
- [Focsa et al., IEEE RADAR 2025, pp. 1-6](https://doi.org/10.1109/RADAR52380.2025.11031947). The [official programme, p. 64](https://confcats-siteplex.s3.us-east-1.amazonaws.com/radar25/IEEE_Radar_2025_Program_V9_050315bd11.pdf#page=64) confirms a sliding boxcar, overlapping spectra and a Fourier transform over looks. The [indexed text, pp. 2-4](https://www.scribd.com/document/1067567930/Vibration-Induced-Micro-Doppler-Estimation-in-Spaceborne-SAR-Images-Using-Doppler-Centroid-Tracking-Across-Azimuth-Sub-Apertures) gives Eqs. 1-4. It shows a one-sample azimuth lag and a minus sign at Eq. 4. The conjugation mark in Eq. 2 is ambiguous in that text. A reversed conjugation order could account for the sign. Avoid combining signs across versions.
- [Focsa et al., IEEE TAES 62, 17647-17665, 2026](https://doi.org/10.1109/TAES.2026.3733933). This is the preferred convention. The [indexed IEEE full text](https://xplorestaging.ieee.org/document/11690844/) exposes the TeX for Eqs. 22 and 23, including conjugation and sign. Sections III-A through III-D describe the main processing. The full publisher PDF did not render directly, so use equation, section and figure locators within the printed page range.

The connection to Biondi is a candidate reconstruction. I found no source establishing identical software, pulse histories, preprocessing or inversion inputs.

</details>

<details>
<summary>Published procedure, formula by formula</summary>

### 1. Start with a focused complex image

[TAES §II, Eqs. 1 and 12-14, then §III, Fig. 4](https://xplorestaging.ieee.org/document/11690844/). Extract the complex region in slant range and azimuth. Keep its phase. The matched-filter equations explain how the focused spectrum arises. The estimation workflow starts after image formation. Applying that matched filter again would alter the phase.

Use the full range support of the crop for each look. Take a forward Fourier transform along azimuth only. The reference convention below uses a negative exponent for that transform. Check the native product convention before mapping frequency bins.

### 2. Choose the subbands and their time axis

[TAES §III-A.1, Eqs. 17-19](https://xplorestaging.ieee.org/document/11690844/). Let B be the processed azimuth bandwidth in Hz. T is its target dwell time. Neither quantity is the radio-frequency chirp bandwidth. N is the number of looks before trimming and p is fractional overlap.

```text
D = 1 + (N - 1)(1 - p)
b = B / D                           bandwidth of one look
Tsa = T / D                         dwell of one look
dt = Tsa (1 - p)                    interval between adjacent centres
fk = -(B - b)/2 + k b (1 - p)      relative band centre, k = 0,...,N-1
1 / ((N - 1) dt) <= fv <= 1 / (2 dt)
```

The expression for fk uses a symmetric tiling of the specified support. The paper's lower limit means observing at least one cycle. For M retained evenly spaced samples, the actual DFT bin step is 1/(M dt). The elapsed span is (M-1) dt. Overlap creates closely related looks. A dense set of centres does not create a longer acquisition.

### 3. Filter and demodulate

[TAES §III-A.2 and §III-C, Eq. 24](https://xplorestaging.ieee.org/document/11690844/). Use the same symmetric equiripple FIR prototype for each band. The authors specify 0.01 dB passband ripple and 80 dB stopband attenuation. Shift its passband to fk. Transform the selected complex band back to the image domain and demodulate it to zero centre frequency. Keep the native sample spacing.

For a band centred at νk cycles per native sample, demodulation multiplies the selected complex field by exp(-2πi νk n). Equivalently, downmix first and low-pass with the prototype. A band cropped to the origin before its inverse transform must be centred correctly. Do not downmix twice. Omitting the step adds the band carrier to each lag phase. Subtracting one scalar average from the resulting series cannot remove that changing carrier.

### 4. Reject unreliable edges

[TAES §III-A.3, Eqs. 20-21](https://xplorestaging.ieee.org/document/11690844/). Use the azimuth chirp rate Ka in Hz/s, with both spectral widths in Hz. C and S are the standard Fresnel integrals.

```text
gap = B/2 - (abs(fk) + b/2)
v   = gap / sqrt(abs(Ka)/2)
rho = sqrt(2) hypot(0.5 - C(v), 0.5 - S(v))
keep if rho <= 10^(-10/20)
```

The authors suggest this -10 dB criterion. The reported two-sample reduction belongs to one ICEYE example. Recompute the mask for each geometry. Preserve surviving times. Never squeeze them back across the full original dwell.

### 5. Estimate the local centroid independently in each look

[TAES §III-B, Eqs. 22-23](https://xplorestaging.ieee.org/document/11690844/), independently consistent with [Madsen 1989, printed p. 137, PDF p. 5, Eqs. 12-19](https://backend.orbit.dtu.dk/ws/files/3674614/Madsen.pdf#page=5). Let s[k,r,n] denote the complex baseband image at look k, range r and azimuth sample n. The paper writes PRF for the sampling rate on that azimuth coordinate.

```text
q[k,r,n] = s[k,r,n] conj(s[k,r,n-1])
z[k,r,n] = sum over local (a,b) of w[a,b] q[k,r-a,n-b]
g[k,r,n] = arg(z[k,r,n]) / (2π)        cycles per azimuth sample
fDC[k,r,n] = +PRF g[k,r,n]             Hz under the paper's sampling model
```

A local rectangle or Gaussian reduces noise. Smaller support limits mixing near heterogeneous scatterers. Average the complex products before phase extraction. Averaging wrapped angles, differencing phase along k, and taking a power-spectrum centre of mass are different estimators.

With a positive complex tone at ν cycles/sample, q has phase +2πν modulo 2π. Reversing conjugation reverses the estimate. Madsen Eqs. 19 and 22 give the ambiguity interval and lag tradeoff. At lag L, the scale is Fs/(2πL) and the total unambiguous frequency width is Fs/L. Focsa uses L=1.

### 6. Keep three corrections separate

1. **Carrier removal** happens in the complex subaperture image and is specified.
2. **Common bias removal** can use a stationary reference. Section III-B discusses this as an option for slow antenna errors. The cited text does not identify an actual reference pixel or establish routine subtraction in each experiment.
3. **Temporal mean removal** would subtract the mean along k. I could not verify a compulsory mean subtraction, detrending step or temporal phase unwrap in this pipeline. Retain the original series. If used, label a centred companion separately. The median subtraction in Eq. 37 occurs later in the spectrum.

### 7. Estimate a spectral line and its concentration

[TAES §III-C, Eqs. 25-34, and §III-D, Eqs. 35-39](https://xplorestaging.ieee.org/document/11690844/). At each fixed pixel take the DFT along k. Equation 34 projects onto harmonic order q with phase 2π q fv fk/Ka. In the linear-chirp model the time coordinate is proportional to fk/Ka, including its sign. The published purity score uses the magnitude spectrum. Squaring it changes the score.

```text
X = abs(DFT_k(fDC))
Y = moving average of X over an odd number of neighbouring bins
Z = max(Y - median(Y), 0)
p[j] = Z[j] / sum(Z)
S_PR = 1 - ((1 / sum(p[j]^2)) - 1) / (M - 1)
```

The paper's formula uses the number of spectral bins. Here M is the retained sequence length with no zero padding. If the cleaned sum vanishes, the score is undefined. The estimated dominant line can depend on pixel location. Fig. 6 demonstrates ambiguity of the amplitude. Fig. 17 finds clean spectra on second-order displaced echoes of the real reflector.

Equation 33 shows that another coherent field can bias the result by an angle proportional to arg(1 + r_c/r_0). A different nearby pixel may therefore have a different harmonic or apparent phase. Inspect a predeclared set of neighbours and report each result.

For scene maps, the authors separately average the magnitudes of the looks. A greatest-of cell-averaging detector compares a candidate with local background and provides a support mask. The spectral-purity threshold tests vibration within that mask. The mask alone does not detect vibration. The authors report a score threshold near 0.74 from their ROC exercise in Fig. 8d. There is no calibration here for another sensor.

</details>

<details>
<summary>Published settings and the remaining choices</summary>

| Source and experiment | Looks | Overlap | Notes |
|---|---:|---:|---|
| [RADAR 2025, p. 4](https://www.scribd.com/document/1067567930/Vibration-Induced-Micro-Doppler-Estimation-in-Spaceborne-SAR-Images-Using-Doppler-Centroid-Tracking-Across-Azimuth-Sub-Apertures) | 128 | 90% | Bridge and water tower, about 4.81 and 4.22 s. Complementary normalized entropy near 0.4. |
| [MIDAS poster, Figs. 5-7](https://lps25.esa.int/lps25-presentations/poster/MIcro-Doppler%20InfrAstructure%20Stability%20Assessment%20using%20SAR%20%28MIDAS%29%20-.pdf#page=1) | 128 | 95% | B = 30.457 kHz, b reported as 4.13 kHz. |
| [TAES 2026, III-A, Fig. 6 and IV-B](https://xplorestaging.ieee.org/document/11690844/) | 100 | 95% | ICEYE spotlight, about 4.88 s. Example rate about 24.37 Hz. |
| [TAES 2026, IV-A simulation](https://xplorestaging.ieee.org/document/11690844/) | 524 | about 99.5% | One-bin steps. About 3.55 s covered by the centroid series. |

The [AIT 2025 book, p. 75, PDF p. 81](https://aitmilan2025.irea.cnr.it/wp-content/uploads/2025/11/abstract_book_XII_AIT.pdf#page=81) independently confirms a two-dimensional sliding window and peak picking. Its comparison used ground radar. The journal's controlled test used a tilted reflector at 0.5 Hz with 15 mm peak-to-peak travel and about 5.4 mm line-of-sight amplitude. Those values describe the validation target.

The conference entropy measure and journal participation ratio have different definitions. Do not interchange the thresholds. I found no exact conference normalization of magnitude versus power in the available text.

**Gaps.** I did not verify a unique filter order, transition width, compensation for group delay, local box dimensions, pooling width, boundary policy or exact detector configuration. Numerical choices in the implementation below are explicitly independent. Parameter sweeps selected against the expected tone should be reported as exploratory.

</details>

<details>
<summary>Adapting the axes to a focused SICD image</summary>

- Keep the native order of range and azimuth. A focused pixel need not be one transmitted pulse apart from its neighbour. Use cycles per native azimuth sample until the sampling conversion has been justified. An arbitrary positive scale does not change the line frequency of a uniformly timed series.
- [NGA's FFT helper](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/processing/sicd/fft_base.py#L198-L242) uses the forward FFT to leave the image domain when the SICD sign is -1. The code below uses this negative-exponent forward convention. A reoriented axis or opposite image sign requires a corresponding transformation of the selected centres.
- For polar format processing, [NGA's inverse PFA](https://github.com/ngageoint/MATLAB_SAR/blob/63f0401726840e82dadb7fdf937c7ec5603e70c5/Processing/IFP/PFA/pfa_inv_mem.m#L43-L87) relates the azimuth spatial frequency to polar angle. At fixed range spatial frequency kR, kAz(t) = kR tan(theta(t)). Use the product's support and origin. If a native column step is Δy metres, the frequency offset in cycles/sample is Δy times the azimuth spatial frequency offset in cycles/metre. Keep any residual spectral-centre terms explicit.
- Sort subbands by the physical times obtained from the product. Sorting by increasing native FFT index may reverse time. This order is independent of the conjugation in Eq. 22. For a real sequence, reversal preserves DFT magnitude. The spectrum alone cannot establish chronology.
- For a nonlinear time map, a uniform spatial tiling may produce nonuniform time steps. Preserve the actual times. Use a nonuniform Fourier projection or a documented resampling step before applying a conventional FFT. A chirp rate in Hz/s cannot be paired with a bandwidth in cycles/metre in Eq. 21.
- A receding range increment in a complex echo convention exp(-i4πR/λ) gives a negative phase increment. This echo sign does not supply a velocity conversion for the long-window focused-image estimator. A frequency in the look history and a local centroid in Hz describe different quantities.

</details>

<details>
<summary>Executable one-pixel reference and checks</summary>

This is an independent implementation of the equations. It estimates the sequence and its spectrum at a fixed pixel. It does not implement a scene-wide detector, amplitude inversion or tomography.

**Inputs.** Use Python with NumPy and SciPy. The function settings assumes a centred, linear chirp, T approximately B/abs(Ka), and known signed Ka. The output centres are in chronological order under that model. Convert the band width and centres from Hz to cycles per sample using the actual grid sampling rate. Add the full-band centre to each relative centre before this conversion. With physical spatial frequencies instead, supply the normalized centres directly.

**Independent choices.** The FIR transition spans 10% of the allocation at each edge. The code tries odd lengths 31, 47, 63 and so on. It keeps the first checked response meeting the tolerance. Choose and log a maximum tap count consistent with the available halo. Convolution is valid-only, with no wrap across image edges. A centred symmetric FIR avoids a group-delay offset. The spatial box defaults to 3 by 3. The local normalized correlation is a quality diagnostic.

The spectral score uses the full unpadded magnitude array, circular three-bin pooling and no default demeaning. The peak comes from the unsmoothed positive-frequency spectrum including Nyquist. The zero bin is excluded from peak selection but retained for purity. Report a separate mean-subtracted control. Weak, tied or noise-only peaks require an explicit decision rule.

```python
import numpy as np
from scipy.signal import remez, freqz
from scipy.special import fresnel

def settings(B, T, Ka, N=100, p=0.95):
    # Constant-rate, centred spectrum. B in Hz, T in s, signed Ka in Hz/s.
    if B <= 0 or T <= 0 or not Ka or N < 3 or not 0 <= p < 1:
        raise ValueError("Invalid aperture")
    D = 1 + (N - 1) * (1 - p)
    b = B / D
    f = np.linspace(-(B-b)/2, (B-b)/2, N)
    gap = np.maximum((B-b)/2 - abs(f), 0)
    S, C = fresnel(gap / np.sqrt(abs(Ka)/2))
    good = np.sqrt(2) * np.hypot(0.5-C, 0.5-S) <= 10**(-10/20)
    ix = np.flatnonzero(good)
    if len(ix) < 3 or np.any(np.diff(ix) != 1):
        raise ValueError("Too few or noncontiguous retained subapertures")
    if Ka < 0:
        ix = ix[::-1]
    return b, f[ix], T * (1-p) / D, ix

def prototype(width, max_taps):
    # Width is the full passband allocation in cycles per native sample.
    # The transition straddles each nominal edge. Its width is our choice.
    fp, fs = 0.45 * width, 0.55 * width
    if not 0 < fp < fs < 0.5:
        raise ValueError("Check normalized bandwidth")
    dp = (10**(0.01/20)-1) / (10**(0.01/20)+1)
    ds = 1e-4
    for m in range(31, max_taps + 1, 16):
        try:
            h = remez(m, [0, fp, fs, 0.5], [1, 0],
                      weight=[1, dp/ds], fs=1.0, maxiter=64)
        except ValueError:
            continue
        freq, H = freqz(h, worN=max(32768, 32*m), fs=1.0,
                        include_nyquist=True)
        if (max(abs(abs(H[freq <= fp])-1)) <= dp and
                max(abs(H[freq >= fs])) <= ds):
            return h
    raise ValueError("Filter specification unmet within allowed support")

def one_pixel(slc, row, col, centres, h, box=(3, 3)):
    # slc[range, azimuth]. Each centre is in cycles per azimuth sample.
    # A centred real FIR on the downmixed patch implements the band selector.
    wr, wa = box
    if min(wr, wa) < 1 or wr % 2 != 1 or wa % 2 != 1:
        raise ValueError("Use odd box dimensions")
    h = np.asarray(h)
    if h.size % 2 != 1 or not np.allclose(h, h[::-1]) or not np.isrealobj(h):
        raise ValueError("Supply a real symmetric odd FIR")
    rows = row + np.arange(-(wr//2), wr//2+1)
    cols = col + np.arange(-(wa//2)-1, wa//2+1)
    half = len(h)//2
    a, b = cols[0]-half, cols[-1]+half+1
    if rows[0] < 0 or rows[-1] >= slc.shape[0] or a < 0 or b > slc.shape[1]:
        raise ValueError("Insufficient halo for lag, window and filter")
    n = np.arange(a, b) - col
    part = np.asarray(slc[rows, a:b], dtype=np.complex128)
    history, quality, level = [], [], []
    for centre in centres:
        base = part * np.exp(-2j*np.pi*centre*n)
        sub = np.stack([np.convolve(r, h, "valid") for r in base])
        later, earlier = sub[:, 1:], sub[:, :-1]
        z = (later * earlier.conj()).sum()
        norm = np.linalg.norm(later) * np.linalg.norm(earlier)
        valid = np.isfinite(norm) and norm > 0 and abs(z) > 0
        history.append(np.angle(z)/(2*np.pi) if valid else np.nan)
        quality.append(abs(z)/norm if valid else np.nan)
        level.append(abs(sub[wr//2, 1+wa//2]))
    return np.array(history), np.array(quality), np.mean(level)

def spectrum(history, dt, pool=3, demean=False):
    x = np.asarray(history, dtype=float)
    m = len(x)
    if (m < 3 or not np.all(np.isfinite(x)) or dt <= 0 or
            pool < 1 or pool % 2 != 1 or pool > m):
        raise ValueError("Invalid sequence or pooling span")
    if demean:
        x = x - x.mean()
    mag = abs(np.fft.fft(x))
    sm = sum(np.roll(mag, j) for j in range(-(pool//2), pool//2+1))/pool
    clean = np.maximum(sm - np.median(sm), 0)
    if clean.sum() == 0 or mag[1:m//2+1].max() == 0:
        return mag, np.nan, np.nan
    mass = clean / clean.sum()
    score = 1 - (1/np.sum(mass**2) - 1)/(m-1)
    peak_bin = 1 + np.argmax(mag[1:m//2+1])
    return mag, score, peak_bin/(m*dt)
```

For a uniform calibrated grid, call settings, then prototype with b/Fs. Pass the complex chip, native indices, normalized centres and taps to one_pixel. Call spectrum with its first output and dt. Multiply the history by Fs only when the physical azimuth sampling interval is established. A stationary-reference control must use the same look list and fixed preprocessing.

**Checks run on algebraic identities only.** The sequence 1, i, -1, -i gives +0.25 cycles/sample. Its conjugate gives -0.25. Downmixing by 0.25 gives zero. A real cosine with that period gives two equal Fourier lines. The unpooled score for 32 samples is 1 - 1/31. An all-zero history has no score. A dimensionless prototype with width 0.2 passed the response check at 223 taps. These checks do not validate a particular sensor or observation.

</details>

<details>
<summary>Available implementations, data and access limits</summary>

The companion [source records](evidence.json) list public locations and access limits.

- [ISCE3, correlation estimator, lines 11-97](https://github.com/isce-framework/isce3/blob/eb8eaf6e1b7716e00f4b0038ce9535a8d776bcbb/python/packages/isce3/signal/doppler_est_func.py#L11-L97) implements the same later-times-conjugate-earlier order and the positive frequency scale. It averages an input block. The analyst still has to construct subapertures and local windows.
- [NGA SarPy, lines 115-179](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/processing/sicd/subaperture.py#L115-L179) illustrates FFT and inverse transforms of selected subbands. [Another public toolkit, lines 55-98](https://github.com/mikhelif/SAR_signal_decomposition_toolkit/blob/1a9c593ace06bdec9e85ddb51d623873da564e5f/sar_decomposition.py#L55-L98) illustrates masking. Check the retained carrier and sample spacing before using either for phase estimation.
- [Crossref's journal entry](https://api.crossref.org/works/10.1109/TAES.2026.3733933) records CC BY 4.0. The indexed equations could be read. Direct IEEE responses here were 418 or an empty 202. The OpenAlex content endpoint required authentication. The poster was checked in indexed text. Direct TLS verification failed.
- The journal reports a serial MATLAB implementation. I did not identify an author-issued code archive, preprint with additional settings or supplement in the checked records. The search covered both DOIs, Crossref links, OpenAlex versions, DataCite, public conference materials and indexed GitHub README files. The Zenodo query timed out. An unindexed or restricted release could still exist.

</details>

