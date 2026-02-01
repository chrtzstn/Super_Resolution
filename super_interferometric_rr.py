import numpy as np
import matplotlib.pyplot as plt

def waveform(T, N):
    zeit = np.arange(-N, N) * (1./N) * T
    wf = np.zeros(len(zeit))
    a = 1.0
    alpha = 0.5
    mask = (zeit>=-a) & (zeit<=a)
    wf[mask] = alpha*zeit[mask]

    b = 4.0
    mask = (zeit>=a) & (zeit<=b)
    wf[mask] = - alpha*(zeit[mask] - 2.0*a)

    c = 6.0
    mask = (zeit>b) & (zeit<=c)
    wf[mask] = -alpha * (b - 2.0*a)

    return zeit, wf

fig, ax = plt.subplots()
time, signal = waveform(10.0, 1000)
ax.plot(time, signal)
ax.grid(True)
plt.show()
