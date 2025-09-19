import numpy as np 
import matplotlib.pyplot as plt  
from scipy.stats import norm, gamma, lognorm  

# Time settings
T = 200  # ms
dt = 1.0  # ms
time = np.arange(0, T, dt)

# Neuron parameters
v_rest = -65.0
v_reset = -70.0
v_th_0 = -52.0

# Kernel time constants
refractory_decay = 5.0
epsilon_decay = 10.0
theta_decay = 50.0

# SRM Kernels
def eta(t): return -10 * np.exp(-t / refractory_decay) * (t >= 0)
def epsilon(t): return 5 * np.exp(-t / epsilon_decay) * (t >= 0)
def theta(t): return 5 * np.exp(-t / theta_decay) * (t >= 0)

# Presynaptic spikes fixed
presynaptic_spikes = {
    0: [20, 40, 50, 65, 80, 95, 110, 120, 140, 160],
    1: [25, 45, 60, 75, 100, 115, 130, 150, 170]
}

# Current sampling settings
num_trials = 100
current_values = np.random.normal(loc=3.0, scale=0.8, size=num_trials)

isi_all = []
spike_counts = []
raster_spikes = []

for trial, current in enumerate(current_values):
    weights = {0: current, 1: current}
    u = np.zeros_like(time) + v_rest
    v_th = np.zeros_like(time) + v_th_0
    spike_times = []
    should_reset_next = False

    for t_idx, t in enumerate(time):
        if should_reset_next:
            u[t_idx] = v_reset
            should_reset_next = False
            continue

        epsp_sum = sum(
            weights[j] * epsilon(t - spike)
            for j in presynaptic_spikes
            for spike in presynaptic_spikes[j]
        )
        refractory_sum = sum(eta(t - tf) for tf in spike_times)
        current_threshold = v_th_0 + sum(theta(t - tf) for tf in spike_times)
        potential = v_rest + epsp_sum + refractory_sum

        if potential >= current_threshold:
            spike_times.append(t)
            u[t_idx] = 30
            should_reset_next = True
        else:
            u[t_idx] = potential

    # ISI & spike count recording
    if len(spike_times) >= 2:
        isi = np.diff(spike_times)
        isi_all.extend(isi)
    spike_counts.append(len(spike_times))
    raster_spikes.append(spike_times)

# ---------------- PLOTTING & SAVING SECTION ----------------

def plot_and_save_distribution(data, title, filename):
    plt.figure(figsize=(10, 6))
    count, bins, _ = plt.hist(data, bins=30, density=True, alpha=0.5, label="Histogram")
    x = np.linspace(min(data), max(data), 1000)

    # Normal fit
    mu, std = norm.fit(data)
    plt.plot(x, norm.pdf(x, mu, std), 'r--', label=f'Normal (μ={mu:.2f}, σ={std:.2f})')

    # Gamma fit
    a, loc, scale = gamma.fit(data)
    plt.plot(x, gamma.pdf(x, a, loc, scale), 'g-', label=f'Gamma (a={a:.2f})')

    # Log-normal fit
    shape, loc, scale = lognorm.fit(data)
    plt.plot(x, lognorm.pdf(x, shape, loc, scale), 'b:', label=f'LogNormal (σ={shape:.2f})')

    plt.title(title)
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

# ISI Distribution
plot_and_save_distribution(
    isi_all,
    "ISI Distribution - SRM Model with Normal Input Current",
    "SRM_Normal_Input_ISI_Distribution.png"
)

# Spike Count Distribution
plot_and_save_distribution(
    spike_counts,
    "Spike Count Distribution - SRM Model with Normal Input Current",
    "SRM_Normal_Input_Spike_Count_Distribution.png"
)

# Raster Plot
plt.figure(figsize=(12, 6))
for i, spikes in enumerate(raster_spikes):
    plt.eventplot(spikes, lineoffsets=i, linelengths=0.8, colors='black')
plt.title("Raster Plot - SRM Model with Normal Input Current")
plt.xlabel("Time (ms)")
plt.ylabel("Trial Index")
plt.grid(True)
plt.tight_layout()
plt.savefig("SRM_Normal_Input_Raster_Plot.png")
plt.show()

 