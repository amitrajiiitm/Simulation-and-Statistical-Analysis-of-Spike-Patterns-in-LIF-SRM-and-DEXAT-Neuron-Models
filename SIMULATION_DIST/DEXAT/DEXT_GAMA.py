import numpy as np  
import matplotlib.pyplot as plt  
from scipy.stats import norm, gamma, lognorm  

# Time parameters
dt = 0.1  # ms
T = 1000  # ms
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

# Sample currents from a Gamma distribution
np.random.seed(42)
num_neurons = 1000
shape_param = 2.0
scale_param = 50.0
currents = np.random.gamma(shape=shape_param, scale=scale_param, size=num_neurons)

# Storage
num_spikes_list = []
avg_isi_list = []
raster_spikes = []

for I in currents:
    v = np.full_like(time, v_rest, dtype=np.float64)
    v_th = np.full_like(time, v_th_base, dtype=np.float64)
    b1 = np.zeros_like(time)
    b2 = np.zeros_like(time)
    spike_times = []

    for t in range(1, len(time)):
        dv = (R * I - (v[t - 1] - v_rest)) / tau_m * dt
        v[t] = v[t - 1] + dv
        v_th[t] = v_th_base + beta1 * b1[t - 1] + beta2 * b2[t - 1]

        if v[t] >= v_th[t]:
            spike_times.append(time[t])
            b1[t] = rho1 * b1[t - 1] + (1 - rho1)
            b2[t] = rho2 * b2[t - 1] + (1 - rho2)
            v[t] = reset_potential
        else:
            b1[t] = rho1 * b1[t - 1]
            b2[t] = rho2 * b2[t - 1]

    num_spikes = len(spike_times)
    num_spikes_list.append(num_spikes)
    if num_spikes > 1:
        isis = np.diff(spike_times)
        avg_isi = np.mean(isis)
    else:
        avg_isi = 0
    avg_isi_list.append(avg_isi)
    raster_spikes.append(spike_times)

# Convert to arrays
num_spikes_array = np.array(num_spikes_list)
avg_isi_array = np.array(avg_isi_list)

# Filter valid data
valid_isis = avg_isi_array[avg_isi_array > 0]
valid_spikes = num_spikes_array[num_spikes_array > 0]

# Compute statistics
def get_stats(data, name):
    stats = {
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'median': np.median(data),
        'var': np.var(data)
    }
    print(f"--- {name} Statistics ---")
    for k, v in stats.items():
        print(f"{k.capitalize()}: {v:.2f}")
    return stats

isi_stats = get_stats(valid_isis, "ISI")
spike_stats = get_stats(valid_spikes, "Spike Count")

# 1. ISI Distribution Plot
plt.figure(figsize=(10, 6))
x1 = np.linspace(isi_stats['min'] * 0.95, isi_stats['max'] * 1.05, 1000)
plt.hist(valid_isis, bins=50, density=True, alpha=0.6, label='Histogram', color='skyblue')
plt.plot(x1, norm.pdf(x1, isi_stats['mean'], isi_stats['std']), label="Normal", linewidth=2)
plt.plot(x1, gamma.pdf(x1, a=2, scale=isi_stats['std']), label="Gamma", linewidth=2)
plt.plot(x1, lognorm.pdf(x1, s=0.5, scale=np.exp(np.mean(np.log(valid_isis)))), label="Log-normal", linewidth=2)
plt.title("ISI Distribution - DEXAT Model with Gamma Inputs")
plt.xlabel("Average ISI (ms)")
plt.ylabel("PDF")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("DEXAT_ISI_Distribution_Gamma_Input.png", dpi=300)
plt.show()

# 2. Spike Count Distribution Plot
plt.figure(figsize=(10, 6))
x2 = np.linspace(spike_stats['min'] * 0.95, spike_stats['max'] * 1.05, 1000)
plt.hist(valid_spikes, bins=50, density=True, alpha=0.6, label='Histogram', color='orange')
plt.plot(x2, norm.pdf(x2, spike_stats['mean'], spike_stats['std']), label="Normal", linewidth=2)
plt.plot(x2, gamma.pdf(x2, a=2, scale=spike_stats['std']), label="Gamma", linewidth=2)
plt.plot(x2, lognorm.pdf(x2, s=0.5, scale=np.exp(np.mean(np.log(valid_spikes)))), label="Log-normal", linewidth=2)
plt.title("Spike Count Distribution - DEXAT Model with Gamma Inputs")
plt.xlabel("Number of Spikes")
plt.ylabel("PDF")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("DEXAT_Spike_Count_Distribution_Gamma_Input.png", dpi=300)
plt.show()

# 3. Raster Plot
plt.figure(figsize=(14, 8))
for i, spikes in enumerate(raster_spikes[:100]):
    plt.vlines(spikes, i + 0.5, i + 1.5)
plt.title("Raster Plot - DEXAT Model with Gamma-Distributed Input Currents")
plt.xlabel("Time (ms)")
plt.ylabel("Neuron Index")
plt.gca().invert_yaxis()  # ← Correct way to invert y-axis
plt.grid(True)
plt.tight_layout()
plt.savefig("DEXAT_Raster_Plot_Gamma_Input.png", dpi=300)
plt.show()