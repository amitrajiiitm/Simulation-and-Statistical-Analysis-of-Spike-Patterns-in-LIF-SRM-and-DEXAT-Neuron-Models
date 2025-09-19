import numpy as np
import matplotlib.pyplot as plt  

# Time settings
T = 200  # ms
dt = 1.0  # ms
time = np.arange(0, T, dt)

# Parameters
v_rest = -65.0
v_th_0 = -52.0
refractory_decay = 5.0
epsilon_decay = 10.0
theta_decay = 50.0

# Spike response kernels
def eta(t):
    return -10 * np.exp(-t / refractory_decay) * (t >= 0)

def epsilon(t):
    return 5 * np.exp(-t / epsilon_decay) * (t >= 0)

def theta(t):
    return 5 * np.exp(-t / theta_decay) * (t >= 0)

# Presynaptic spikes and weights
presynaptic_spikes = {
    0: [20, 40, 50, 65, 80, 95, 110, 120, 140, 160],
    1: [25, 45, 60, 75, 100, 115, 130, 150, 170]
}
weights = {
    0: 3.5,
    1: 3.0
}

# Initialization
u = np.zeros_like(time) + v_rest
v_th = np.zeros_like(time) + v_th_0
spike_times = []

# Simulation
for t_idx, t in enumerate(time):
    # Refractory kernel effect from past spikes
    refractory_sum = sum([eta(t - tf) for tf in spike_times])

    # EPSP contribution from presynaptic neurons
    epsp_sum = 0
    for j in presynaptic_spikes:
        for spike_time in presynaptic_spikes[j]:
            epsp_sum += weights[j] * epsilon(t - spike_time)

    # Dynamic threshold with θ kernel
    v_th[t_idx] = v_th_0 + sum([theta(t - tf) for tf in spike_times])

    # Total membrane potential
    u[t_idx] = v_rest + refractory_sum + epsp_sum

    # Spike detection and visual spike injection
    if u[t_idx] >= v_th[t_idx]:
        spike_times.append(t)

        # Inject artificial spike peak (for visualization)
        u[t_idx] = 30  # spike peak
        if t_idx + 1 < len(u):
            u[t_idx + 1] = v_rest - 5  # post-spike drop

        print(f"🔔 Spike fired at t = {t} ms")
        print(f"   ➤ Membrane Potential u(t) = {u[t_idx]:.2f} mV")
        print(f"   ➤ Threshold v_th(t)       = {v_th[t_idx]:.2f} mV\n")

# Plotting
plt.figure(figsize=(12, 8))

# Plot membrane potential and threshold
plt.subplot(2, 1, 1)
plt.plot(time, u, label='Membrane Potential u(t)', color='blue')
plt.plot(time, v_th, '--', label='Threshold v_th(t)', color='orange')
plt.axhline(v_rest, linestyle='--', color='gray', label='Resting Potential')

# Mark spike times
for t_spike in spike_times:
    plt.axvline(t_spike, color='red', linestyle=':', alpha=0.4)

plt.title("Spike Response Model (SRM) with Threshold Dynamics and Visual Spikes")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (mV)")
plt.legend()
plt.grid(True)

# Optional spike raster plot
plt.subplot(2, 1, 2)
plt.eventplot(spike_times, colors='red', lineoffsets=1, linelengths=0.9)
plt.title("Spike Train")
plt.xlabel("Time (ms)")
plt.yticks([])
plt.grid(True)

plt.tight_layout()
plt.show()
