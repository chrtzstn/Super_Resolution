import numpy as np
import matplotlib.pyplot as plt
from scipy import signal as sgnl
from scipy.fft import fft, fftfreq, fftshift


def waveform(t_max, n_smpls):
    # zeit = np.linspace(-t_max / 2.0, t_max / 2.0, n_smpls, endpoint=False)
    zeit = np.arange(-n_smpls, n_smpls) * (1./n_smpls) * t_max
    wf = np.zeros(len(zeit))
    a = 1.0
    h = 0.7
    alpha = h / a
    mask = (zeit >= -a) & (zeit <= a)
    wf[mask] = alpha * zeit[mask]

    b = (2.0 * h + 1) / alpha
    mask = (zeit >= a) & (zeit <= b)
    wf[mask] = - alpha * (zeit[mask] - 2.0 * a)

    mask = (zeit >= -b) & (zeit <= -a)
    wf[mask] = - alpha * (zeit[mask] + 2.0 * a)

    c = 6.0
    mask = (zeit >= b) & (zeit <= c)
    wf[mask] = - 1.0
    mask = (zeit >= -c) & (zeit <= -b)
    wf[mask] = 1.0

    d = b - 2.0 * a + c
    mask = (zeit > c) & (zeit <= d)
    wf[mask] = alpha * (zeit[mask] - d)
    mask = (zeit >= -d) & (zeit <= -c)
    wf[mask] = alpha * (zeit[mask] + d)

    return zeit, wf


T = 10.0
N = 1000
time, signal = waveform(T, 1000)
N_fft = 2 ** (int(np.ceil(np.log2(N))) + 2)
sig_spectrum = np.abs(fftshift(fft(signal, N_fft)))
freq = fftshift(fftfreq(N_fft, T / N_fft))

fs = 0.5 * N / T  # sampling frequency and number of taps
f_c, width = 0.01, 1.0  # corner frequency (-6 dB gain)
taps = [20, 40, 60]  # number of taps

fg, (ax0, ax1) = plt.subplots(2, 1, sharex='all', layout="constrained",
                              figsize=(10, 8))
ax0.set_title(rf"Response of ${f_c}\,$Hz low-pass Filter with " +
              rf"${width}\,$Hz transition region")
ax0.set(ylabel="Gain in dB", xlim=(0, fs / 2))
ax1.set(xlabel=rf"Frequency $f\,$ in hertz (sampling frequency $f_S={fs}\,$Hz)",
        ylabel="Phase in Degrees")

for n in taps:  # calculate filter and plot response:
    bb = sgnl.firwin(n, f_c, width=width, fs=fs)
    f, H = sgnl.freqz(bb, fs=fs)  # calculate frequency response
    H_dB, H_ph = 20 * np.log10(abs(H)), np.rad2deg(np.unwrap(np.angle(H)))
    H_ph[H_dB < -150] = np.nan
    ax0.plot(f, H_dB, alpha=.5, label=rf"{n} taps")
    ax1.plot(f, H_ph, alpha=.5, label=rf"{n} taps")
for ax_ in (ax0, ax1):
    ax_.axvspan(f_c - width / 2, f_c + width / 2, color='gray', alpha=.25)
    ax_.axvline(f_c, color='gray', linestyle='--', alpha=.5)
    ax_.grid()
    ax_.legend()
plt.show()

bb = sgnl.firwin(100, f_c, width=width, fs=fs)

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.plot(bb)
ax.grid(True)
plt.show()

signal_filtered = sgnl.lfilter(bb, 1, signal)

fig, ax = plt.subplots(2, 1, figsize=(12, 10))
ax[0].plot(time, signal)
ax[0].plot(time, signal_filtered, color='red')
# ax[0].plot(bb)
ax[0].legend(['Original Signal', 'Filtered Signal'])
ax[0].grid(True)
ax[0].set_title('Waveform')
ax[0].set_xlabel('Time [s]')
ax[0].set_ylabel('Amplitude')

sig_spectrum_dB = 20 * np.log10(sig_spectrum)
ax[1].plot(freq, sig_spectrum_dB)
ax[1].grid(True)
ax[1].set_title('Signal Spectrum')
ax[1].set_xlabel('Frequency [Hz]')
ax[1].set_ylabel('Amplitude')
ax[1].set_xlim([-20, 20])
ax[1].set_ylim([-10, np.ceil(0.1*max(sig_spectrum_dB))*10.0])
plt.tight_layout()
plt.show()
