import numpy as np
import matplotlib.pyplot as plt

# =====================================
# Physical Constants
# =====================================
G = 6.67430e-11
c = 299792458
hbar = 1.0545718e-34
k_B = 1.380649e-23

# =====================================
# Initial Black Hole
# =====================================
M0 = 1e7  # kg

# Total simulation time
t_max = 100000
N = 5000

t = np.linspace(0, t_max, N)
dt = t[1] - t[0]

# =====================================
# Hawking Functions
# =====================================
def hawking_temperature(M):
    return (hbar * c**3) / (8 * np.pi * G * M * k_B)

def hawking_mass_loss(M):
    return hbar * c**4 / (15360 * np.pi * G**2 * M**2)

def schwarzschild_radius(M):
    return 2 * G * M / c**2

# =====================================
# Numerical Evolution
# =====================================
M = np.zeros(N)
M[0] = M0

for i in range(1, N):

    dMdt = hawking_mass_loss(M[i - 1])

    M[i] = M[i - 1] - dMdt * dt

    if M[i] <= 0:
        M[i:] = np.nan
        break

# =====================================
# Derived Quantities
# =====================================
T = hawking_temperature(M)
R = schwarzschild_radius(M)
E = (M0 - M) * c**2

# =====================================
# Plot Style
# =====================================
plt.style.use("dark_background")

fig, axs = plt.subplots(
    3,
    1,
    figsize=(10, 9),
    sharex=True
)

plt.subplots_adjust(hspace=0.45)

# =====================================
# Mass
# =====================================
axs[0].plot(
    t,
    M,
    linewidth=2.5
)

axs[0].set_title("Black Hole Mass Evolution")
axs[0].set_ylabel("Mass (kg)")
axs[0].grid(True)

# =====================================
# Temperature
# =====================================
axs[1].plot(
    t,
    T,
    linewidth=2.5
)

axs[1].set_yscale("log")
axs[1].set_title("Hawking Temperature")
axs[1].set_ylabel("Temperature (K)")
axs[1].grid(True)

# =====================================
# Radius
# =====================================
axs[2].plot(
    t,
    R,
    linewidth=2.5
)

axs[2].set_title("Schwarzschild Radius")
axs[2].set_ylabel("Radius (m)")
axs[2].set_xlabel("Time (s)")
axs[2].grid(True)

plt.tight_layout()
plt.show()

# =====================================
# Report
# =====================================
print("\n===== BLACK HOLE REPORT =====")
print(f"Initial Mass : {M0:.3e} kg")
print(f"Final Mass   : {np.nanmin(M):.3e} kg")
print(f"Max Temp     : {np.nanmax(T):.3e} K")
print(f"Final Radius : {np.nanmin(R):.3e} m")
print(f"Energy Lost  : {np.nanmax(E):.3e} J")