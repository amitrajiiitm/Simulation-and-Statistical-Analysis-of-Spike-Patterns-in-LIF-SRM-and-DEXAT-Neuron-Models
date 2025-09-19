import numpy as np 
import matplotlib.pyplot as plt 

# Time parameters
dt = .5  # ms
T = 300  # Total simulation time in ms
time = np.arange(0, T, dt)

# Neuron parameters
tau_m = 20
R = 1
v_rest = -70
v_th_base = -55
spike_potential = 30
reset_potential = v_rest

# DEXAT adaptation parameters
tau_b1 = 10
tau_b2 = 100
beta1 = 120
beta2 = 60

rho1 = np.exp(-dt / tau_b1)
rho2 = np.exp(-dt / tau_b2)

# Input current
I = 100

# Initialize arrays
v = np.full_like(time, v_rest, dtype=np.float64)
v_plot = np.full_like(time, v_rest, dtype=np.float64)
v_th = np.full_like(time, v_th_base, dtype=np.float64)
b1 = np.zeros_like(time)
b2 = np.zeros_like(time)
spike_times = []

# Simulation loop
for t in range(1, len(time)):
    dv = (R * I - (v[t - 1] - v_rest)) / tau_m * dt
    v[t] = v[t - 1] + dv
 
    # Compute threshold BEFORE spike
    v_th[t] = v_th_base + beta1 * b1[t - 1] + beta2 * b2[t - 1]

    if v[t] >= v_th[t]:
        v_plot[t] = spike_potential
        spike_times.append(time[t])
        z_t = 1

        # Update b1 and b2 after spike
        b1[t] = rho1 * b1[t - 1] + (1 - rho1) * z_t
        b2[t] = rho2 * b2[t - 1] + (1 - rho2) * z_t

        # Recompute v_th after adaptation update
        updated_v_th = v_th_base + beta1 * b1[t] + beta2 * b2[t]

        # Reset voltage
        v[t] = reset_potential

        # Print updated threshold
        print(f"🔥 Spike at t={time[t]:.1f} ms | Updated Vth={updated_v_th:.2f} mV")
        
        # Use updated threshold for plotting
        v_th[t] = updated_v_th
    else:
        z_t = 0
        b1[t] = rho1 * b1[t - 1]
        b2[t] = rho2 * b2[t - 1]
        v_plot[t] = v[t]

# -------------------- PLOTS ------------------------

# 1. Membrane potential and adaptive threshold
plt.figure(figsize=(12, 6))
plt.plot(time, v_plot, label="Membrane Potential (mV)", color='blue')
plt.plot(time, v_th, label="Adaptive Threshold Vth (mV)", color='red', linestyle='--')
for spike in spike_times:
    plt.axvline(spike, color='k', linestyle=':', alpha=0.5)
plt.xlabel("Time (ms)")
plt.ylabel("Potential (mV)")
plt.title("DEXAT Neuron: Membrane Potential & Adaptive Threshold")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('dext_spike_plot.png', dpi=300)
plt.show()