import numpy as np
import matplotlib.pyplot as plt

fs = 5000
t = np.linspace(0, 0.2, fs)
f = 50

normal = np.sin(2 * np.pi * f * t)

sag = np.sin(2 * np.pi * f * t)
sag[int(0.05*fs):int(0.15*fs)] *= 0.5

swell = np.sin(2 * np.pi * f * t)
swell[int(0.05*fs):int(0.15*fs)] *= 1.5

harmonics = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 3 * f * t)

plt.figure(figsize=(10, 8))

plt.subplot(4,1,1)
plt.plot(t, normal)
plt.title("Normal Voltage")

plt.subplot(4,1,2)
plt.plot(t, sag)
plt.title("Voltage Sag")

plt.subplot(4,1,3)
plt.plot(t, swell)
plt.title("Voltage Swell")

plt.subplot(4,1,4)
plt.plot(t, harmonics)
plt.title("Harmonics")

plt.tight_layout()
plt.show()
