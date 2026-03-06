import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import signal as sgnl
from scipy.fft import fft, fftfreq, fftshift

matplotlib.use('TkAgg')


def waveform(zeit, tau, a=1.0, h=0.7, c=10.0):
    wf = np.zeros(len(zeit))
    alpha = h / a

    ########## between -a and a
    mask = (zeit >= -a + tau) & (zeit <= a + tau)
    wf[mask] = alpha * (zeit[mask] - tau)

    ########## between a and b
    b = (2.0 * h + 1) / alpha
    mask = (zeit >= a + tau) & (zeit <= b + tau)
    wf[mask] = - alpha * (zeit[mask] - tau - 2.0 * a)

   ########## between -b and -a
    mask = (zeit >= -b + tau) & (zeit <= -a + tau)
    wf[mask] = - alpha * (zeit[mask] - tau + 2.0 * a)

    mask = (zeit >= b + tau) & (zeit <= c + tau)
    wf[mask] = - 1.0

    mask = (zeit >= -c + tau) & (zeit <= -b + tau)
    wf[mask] = 1.0

    ######### between c and d
    d = b - 2.0 * a + c
    mask = (zeit > c + tau) & (zeit <= d + tau)
    wf[mask] = alpha * (zeit[mask] - tau - d)

    ######### between -d and -c
    mask = (zeit >= -d + tau) & (zeit <= -c + tau)
    wf[mask] = alpha * (zeit[mask] - tau + d)

    return wf


T = 20.0
N = 1000
time = np.arange(-N, 2*N) * (T/N)
signal = waveform(time,0.0)

delay = input("delay")
if not delay:
    delay = 1.0
    print(f"delay = {delay}")
signal_tau = waveform(time, delay)
N_fft = 2 ** (int(np.ceil(np.log2(N))) + 2)
sig_spectrum = np.abs(fftshift(fft(signal, N_fft)))
freq = fftshift(fftfreq(N_fft, T / N_fft))


# windows = ['blackman', 'hamming', 'hann', 'bartlett', 'flattop']
# window = windows[4]

fs = N / T  # sampling frequency
f_c, width = 0.2, 0.5
bb = sgnl.firwin(numtaps=200, cutoff=f_c, width=width, fs=fs)

fig, ax = plt.subplots(2, 1, figsize=(10, 8))
ax[0].plot(bb)
ax[0].set_title(f"FIR Filter, $f_c$ = {f_c:.2f}, width = {width:.2f}", fontsize=18)
ax[0].set_xlabel('Index', fontsize=16)
ax[0].grid(True)

bb_spectrum = 20.0 * np.log10(np.abs(fftshift(fft(bb, N_fft))))
ax[1].plot(freq, bb_spectrum)
# ax[1].set_title(f"FIR Filter Spectrum", fontsize=20)
ax[1].set_xlabel('Frequency [Hz]', fontsize=16)
ax[1].set_ylabel('Spectrum [dB]', fontsize=16)
ax[1].set_xlim([-20.0*width, 20.0*width])
ceil_dB = np.ceil(0.1*max(bb_spectrum))*10.0
ax[1].set_ylim([ceil_dB-100.0, ceil_dB])
ax[1].grid(True)
plt.show(block=False)

signal_filtered = sgnl.lfilter(bb, 1, signal)
signal_filtered_tau = sgnl.lfilter(bb, 1, signal_tau)
signal_sum = signal_filtered + signal_filtered_tau
signal_conv = sgnl.convolve(signal_sum, signal_filtered, mode='same')

fig, ax = plt.subplots(2, 1, figsize=(12, 10))
ax[0].plot(time, signal)
# ax[0].plot(time, signal_tau, color='green')
ax[0].plot(time, signal_filtered, color='blue')
# ax[0].plot(time, signal_filtered_tau, color='green')
# ax[0].plot(bb)
ax[0].legend(['Original Signal', 'Filtered Signal'], fontsize=12)
ax[0].grid(True)
ax[0].set_title('Waveform', fontsize=20)
ax[0].set_xlabel('Time [s]', fontsize=16)
ax[0].set_ylabel('Amplitude', fontsize=16)

sig_spectrum_dB = 20 * np.log10(sig_spectrum)
ax[1].plot(freq, sig_spectrum_dB, label='Original Signal')
sig_spectrum = np.abs(fftshift(fft(signal_filtered, N_fft)))
sig_spectrum_dB = 20 * np.log10(sig_spectrum)
ax[1].plot(freq, sig_spectrum_dB, color='red', label='Filtered Signal')
ax[1].grid(True)
# ax[1].set_title('Signal Spectrum', fontsize=20)
ax[1].set_xlabel('Frequency [Hz]', fontsize=16)
ax[1].set_ylabel('Amplitude [dB]', fontsize=16)
ax[1].legend(loc='upper right', fontsize=12)
ax[1].set_xlim([-20.0, 20.0])
ax[1].set_ylim([-50, np.ceil(0.1*max(sig_spectrum_dB))*10.0])
plt.tight_layout()
plt.show(block=False)

fig, ax = plt.subplots(2, 1, figsize=(12, 10))
# ax[0].plot(time, signal)
# ax[0].plot(time, signal_tau, color='green')
ax[0].plot(time, signal_filtered, color='red', label='signal_filtered')
ax[0].plot(time, signal_filtered_tau, color='red', label='signal_filtered_tau')
ax[0].plot(time, signal_sum, color='blue', label='signal_sum')
# ax[0].plot(bb)
ax[0].legend(['Signal', 'Signal_tau'], fontsize=12)
ax[0].grid(True)
ax[0].set_title(f"Waveforms, delay = {delay :.3f}", fontsize=20)
ax[0].set_xlabel('Time [s]', fontsize=16)
ax[0].set_ylabel('Amplitude', fontsize=16)

# sig_spectrum_dB = 20 * np.log10(sig_spectrum)
# ax[1].plot(freq, sig_spectrum_dB, label='Original Signal')
# sig_spectrum = np.abs(fftshift(fft(signal_filtered, N_fft)))
# sig_spectrum_dB = 20 * np.log10(sig_spectrum)
ax[1].plot(time, np.abs(signal_conv), color='green', label='signal_corr')
ax[1].grid(True)
ax[1].set_title('Signal Sum', fontsize=20)
ax[1].set_xlabel('Time', fontsize=16)
ax[1].set_ylabel('Amplitude', fontsize=16)
ax[1].legend(loc='upper right', fontsize=12)
# ax[1].set_xlim([-20, 20])
# ax[1].set_ylim([-10, np.ceil(0.1*max(sig_spectrum_dB))*10.0])
plt.tight_layout()
plt.show()
