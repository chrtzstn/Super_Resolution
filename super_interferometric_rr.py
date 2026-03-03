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
delay = 20.0
signal_tau = waveform(time, delay)
N_fft = 2 ** (int(np.ceil(np.log2(N))) + 2)
sig_spectrum = np.abs(fftshift(fft(signal, N_fft)))
freq = fftshift(fftfreq(N_fft, T / N_fft))


# windows = ['blackman', 'hamming', 'hann', 'bartlett', 'flattop']
# window = windows[4]

fs = 0.5 * N / T  # sampling frequency
f_c, width = 0.1, 1.0
bb = sgnl.firwin(numtaps=200, cutoff=f_c, width=width, fs=fs)

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.plot(bb)
ax.set_title(f"FIR Filter, delay = {delay:.3f}", fontsize=20)
ax.set_xlabel('Index', fontsize=16)
ax.grid(True)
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
ax[1].set_title('Signal Spectrum', fontsize=20)
ax[1].set_xlabel('Frequency [Hz]', fontsize=16)
ax[1].set_ylabel('Amplitude [dB]', fontsize=16)
ax[1].legend(loc='upper right', fontsize=12)
ax[1].set_xlim([-20, 20])
ax[1].set_ylim([-10, np.ceil(0.1*max(sig_spectrum_dB))*10.0])
plt.tight_layout()
plt.show(block=False)

fig, ax = plt.subplots(2, 1, figsize=(12, 10))
# ax[0].plot(time, signal)
# ax[0].plot(time, signal_tau, color='green')
ax[0].plot(time, signal_filtered, color='red')
ax[0].plot(time, signal_filtered_tau, color='red')
ax[0].plot(time, signal_sum, color='blue', label='signal_sum')
# ax[0].plot(bb)
ax[0].legend(['Signal', 'Signal_tau'], fontsize=12)
ax[0].grid(True)
ax[0].set_title(f"Waveforms, delay = {delayn :.3f}", fontsize=20)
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
