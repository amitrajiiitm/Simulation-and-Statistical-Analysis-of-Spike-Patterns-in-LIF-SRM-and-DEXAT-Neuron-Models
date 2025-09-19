import numpy as np
import matplotlib.pyplot as plt

dt = 0.1
T = 500
time = np.arange(0, T, dt)

tau_m = 20.0
R = 1.0
v_rest = -70.0
v_th0 = -55.0
reset_potential = v_rest
spike_peak = 30.0

theta0 = 5.0
tau_theta = 50.0

I = 20.0

u = np.ones_like(time) * v_rest
u_plot = u.copy()
spikes = np.zeros_like(time, dtype=bool)

theta = 0.0
v_th = np.ones_like(time) * v_th0

for t in range(1, len(time)):
    u[t] = v_rest + R*I + (u[t-1] - (v_rest + R*I)) * np.exp(-dt/tau_m)
    theta *= np.exp(-dt / tau_theta)
    v_th[t] = v_th0 + theta
    if u[t] >= v_th[t]:
        spikes[t] = True
        u[t] = reset_potential
        u_plot[t] = spike_peak
        theta += theta0
    else:
        u_plot[t] = u[t]

plt.figure(figsize=(10, 5))
plt.plot(time, u_plot, label="Membrane potential u(t)", color="b")
plt.plot(time, v_th, '--', label="Threshold v_th(t)", color="r")
plt.axhline(v_rest, color="k", linestyle=":", label="Resting potential")
plt.title("Adaptive LIF neuron (discrete-time)")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (mV)")
plt.legend()
plt.grid(True)
plt.show()
