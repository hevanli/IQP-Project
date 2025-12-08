import numpy as np
import matplotlib.pyplot as plt

# Parameters
N = 8            # VERY low spatial resolution
L = 0.5
dx = 2 * L / N
x = np.linspace(-L, L, N,endpoint=False)

v = 5.0          # advection speed
D = 0.5         # diffusion coefficient
dt = 0.001       # time step (small for stability)
steps = 100      # time steps

# Initial delta-like pulse
c = np.zeros(N)
c[N//2] = 1.0
print(c)

def step(u):
    un = u.copy()
    u_ip1 = np.roll(u, -1)
    u_im1 = np.roll(u, 1)

    adv  = -v * (u - u_im1) / dx
    diff = D * (u_ip1 - 2*u + u_im1) / dx**2

    return un + dt * (adv + diff)

# Space-time storage
C = np.zeros((steps, N))
C[0] = c.copy()

# Time stepping
for t in range(1, steps):
    c = step(c)
    C[t] = c.copy()

# Plot
plt.figure(figsize=(7, 5))

plt.imshow(
    C,
    extent=[x[0], x[-1], 0, steps*dt],
    origin='lower',
    aspect='auto',
    cmap='hot',
    interpolation='spline36'   # ★ smooths the plot for small N
)

plt.xlabel("x")
plt.ylabel("time")
plt.title("Advection–Diffusion (N = 8 Spatial Points)")
plt.colorbar(label="Concentration")

plt.show()

