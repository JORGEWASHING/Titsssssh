

# Experiment 1: To verify Linearity property of DFT 
import numpy as np 
import matplotlib.pyplot as plt 
x1 = np.array([1, 2, 3, 4, 0, 0, 0, 0], dtype=complex) 
x2 = np.array([0, 1, 0, 1, 0, 0, 0, 0], dtype=complex) 
a, b = 2, 3  
X1 = np.fft.fft(x1) 
X2 = np.fft.fft(x2) 
lhs = np.fft.fft(a * x1 + b * x2) 
rhs = a * X1 + b * X2 
print("Linearity Property Verified:", np.allclose(lhs, rhs)) 
plt.figure(figsize=(10, 4)) 
plt.subplot(1, 2, 1) 
plt.stem(np.abs(lhs), 'b', markerfmt='bo', label='|DFT[ax1+bx2]|') 
plt.title("LHS: |DFT[ax1 + bx2]|") 
plt.xlabel("Frequency Index") 
plt.ylabel("Magnitude") 
plt.legend() 
plt.subplot(1, 2, 2) 
plt.stem(np.abs(rhs), 'r', markerfmt='ro', label='|a*DFT[x1] + 
b*DFT[x2]|') 
plt.title("RHS: |aDFT[x1] + bDFT[x2]|") 
plt.xlabel("Frequency Index") 
plt.ylabel("Magnitude") 
plt.legend() 
plt.tight_layout() 
plt.show() 
# Experiment 2: To verify Convolution property of DFT 
import numpy as np 
import matplotlib.pyplot as plt 
x = np.array([1, 2, 3, 4]) 
h = np.array([0.5, 1, 0.5]) 
y_time = np.convolve(x, h) 
L = len(x) + len(h) - 1 
y_freq = np.fft.ifft( np.fft.fft(x, L) * np.fft.fft(h, L) ) 
print("Convolution Property Verified:", np.allclose(y_time, 
y_freq.real)) 
plt.figure(figsize=(10, 6)) 
plt.subplot(2, 1, 1) 
plt.stem(y_time, 'b', markerfmt='bo', label='LHS: Time Convolution') 
plt.title("Convolution Property Verification") 
plt.ylabel("Amplitude") 
plt.legend() 
plt.subplot(2, 1, 2) 
plt.stem(y_freq.real, 'r', markerfmt='ro', label='RHS: Frequency 
Multiplication') 
plt.xlabel("n") 
plt.ylabel("Amplitude") 
plt.legend() 
plt.tight_layout() 
plt.show() 
# Experiment 3: To verify Time Shifting property of DFT 
import numpy as np 
import matplotlib.pyplot as plt 
x = np.array([1, 2, 3, 4, 0, 0, 0, 0]) 
k_shift = 2 
N = len(x) 
x_shifted = np.roll(x, k_shift) 
lhs = np.fft.fft(x_shifted) 
X = np.fft.fft(x) 
k = np.arange(N) 
twiddle_factor = np.exp(-1j * 2 * np.pi * k * k_shift / N) 
rhs = X * twiddle_factor 
print("Time Shifting Property Verified:", np.allclose(lhs, rhs)) 
plt.figure(figsize=(10, 4)) 
plt.subplot(1, 2, 1) 
plt.stem(np.abs(lhs), 'b', markerfmt='bo', label='LHS: 
|DFT(x_shifted)|') 
plt.title("LHS: Shift in Time") 
plt.ylabel("Magnitude") 
plt.legend() 
plt.subplot(1, 2, 2) 
plt.stem(np.abs(rhs), 'r', markerfmt='ro', label='RHS: |X[k] * 
Twiddle|') 
plt.title("RHS: Phase-Shift in Frequency") 
plt.ylabel("Magnitude") 
plt.legend() 
plt.tight_layout() 
plt.show() 
# Experiment 4: To perform linear convolution of two sequences using 
DFT 
import numpy as np 
import matplotlib.pyplot as plt 
x_str = input("Enter the first sequence x[n] (space-separated): 
").split() 
h_str = input("Enter the second sequence h[n] (space-separated): 
").split() 
x = np.array([float(i) for i in x_str]) 
h = np.array([float(i) for i in h_str]) 
L = len(x) + len(h) - 1 
y_dft_method = np.fft.ifft( np.fft.fft(x, L) * np.fft.fft(h, L) ) 
y_dft_method = y_dft_method.real 
print("\nInput x:", x) 
print("Input h:", h) 
print("Result using DFT method:", np.round(y_dft_method, 4)) 
plt.figure(figsize=(8, 4)) 
plt.stem(y_dft_method, 'b', markerfmt='bo') 
plt.title("Result of Linear Convolution via DFT") 
plt.xlabel("n") 
plt.ylabel("Amplitude") 
plt.grid(True) 
plt.show() 
# Experiment 5: To obtain Discrete Fourier Transform (DFT) and its 
Inverse (IDFT) 
import numpy as np 
import matplotlib.pyplot as plt 
x_str = input("Enter the sequence x[n] (space-separated): ").split() 
x = np.array([float(i) for i in x_str]) 
Xk = np.fft.fft(x) 
xn_recon = np.fft.ifft(Xk) 
print("\nOriginal sequence:", x) 
print("Reconstructed sequence (real part):", np.round(xn_recon.real, 
4)) 
print("\nDFT and IDFT successful:", np.allclose(x, xn_recon.real)) 
plt.figure(figsize=(12, 8)) 
plt.subplot(2, 2, 1) 
plt.stem(x, 'b', markerfmt='bo') 
plt.title("Input Sequence x[n]") 
plt.ylabel("Amplitude") 
plt.subplot(2, 2, 2) 
plt.stem(xn_recon.real, 'g', markerfmt='go') 
plt.title("Reconstructed IDFT Signal x[n]") 
plt.ylabel("Amplitude") 
plt.subplot(2, 2, 3) 
plt.stem(np.abs(Xk), 'r', markerfmt='ro') 
plt.title("DFT Magnitude |X[k]|") 
plt.xlabel("Frequency Index k") 
plt.ylabel("Magnitude") 
plt.subplot(2, 2, 4) 
plt.stem(np.angle(Xk), 'm', markerfmt='mo') 
plt.title("DFT Phase Angle(X[k])") 
plt.xlabel("Frequency Index k") 
plt.ylabel("Phase (Radians)") 
plt.tight_layout() 
plt.show() 
# Experiment 6: IIR Butterworth Low Pass Filter 
import numpy as np 
import matplotlib.pyplot as plt 
from scipy.signal import butter, freqz, buttord 
fs = float(input("Enter Sampling Frequency (Hz): ")) 
fp = float(input("Enter Passband Frequency (Hz): ")) 
fsb = float(input("Enter Stopband Frequency (Hz): ")) 
Ap = float(input("Enter Passband Ripple (dB): ")) 
As = float(input("Enter Stopband Attenuation (dB): ")) 
wp = fp / (fs / 2) 
ws = fsb / (fs / 2) 
N, Wn = buttord(wp, ws, Ap, As) 
b, a = butter(N, Wn, btype='low', analog=False) 
print("\n--- Filter Designed ---") 
print(f"Calculated Filter Order (N): {N}") 
print(f"Calculated Cutoff Frequency (Wn): {Wn:.4f} (Normalized)") 
w, h = freqz(b, a, worN=1024) 
freq_hz = w * fs / (2 * np.pi) 
plt.figure(figsize=(10, 6)) 
plt.plot(freq_hz, 20 * np.log10(abs(h)), 'b') 
plt.title(f"Butterworth Lowpass Filter Response (Order N={N})") 
plt.xlabel('Frequency [Hz]') 
plt.ylabel('Gain [dB]') 
plt.grid(True) 
plt.axvline(fp, color='green', linestyle='--', label=f"Passband Edge 
({fp} Hz)") 
plt.axvline(fsb, color='red', linestyle='--', label=f"Stopband Edge 
({fsb} Hz)") 
plt.legend() 
plt.show() 
# Experiment 7: IIR Butterworth High Pass Filter 
import numpy as np 
import matplotlib.pyplot as plt 
from scipy.signal import butter, freqz, buttord 
fs = float(input("Enter Sampling Frequency (Hz): ")) 
fp = float(input("Enter Passband Frequency (Hz): ")) 
fsb = float(input("Enter Stopband Frequency (Hz): ")) 
Ap = float(input("Enter Passband Ripple (dB): ")) 
As = float(input("Enter Stopband Attenuation (dB): ")) 
wp = fp / (fs / 2) 
ws = fsb / (fs / 2) 
N, Wn = buttord(wp, ws, Ap, As) 
b, a = butter(N, Wn, btype='high', analog=False) 
print("\n--- Filter Designed ---") 
print(f"Calculated Filter Order (N): {N}") 
print(f"Calculated Cutoff Frequency (Wn): {Wn:.4f} (Normalized)") 
w, h = freqz(b, a, worN=1024) 
freq_hz = w * fs / (2 * np.pi) 
plt.figure(figsize=(10, 6)) 
plt.plot(freq_hz, 20 * np.log10(abs(h)), 'b') 
plt.title(f"Butterworth Highpass Filter Response (Order N={N})") 
plt.xlabel('Frequency [Hz]') 
plt.ylabel('Gain [dB]') 
plt.grid(True) 
plt.axvline(fsb, color='red', linestyle='--', label=f"Stopband Edge 
({fsb} Hz)") 
plt.axvline(fp, color='green', linestyle='--', label=f"Passband Edge 
({fp} Hz)") 
plt.legend() 
plt.show()
