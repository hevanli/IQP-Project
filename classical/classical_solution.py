import numpy as np
import matplotlib.pyplot as plt

# --- Parameters ---
N = 16                # number of grid points
L = 0.5
dx = 2 * L / N
dt = 0.001
U = 10.0              # advection speed
D = 1.0            # diffusion coefficient
steps = 500

# --- Grid and initial condition ---
x = np.linspace(-L, L, N, endpoint=False)
print(x)
#u = np.exp(-1 * x * x) # example initial condition
u = np.zeros(N)
u[8] = 1.0 / dx

def step(u):
    u_new = np.zeros_like(u)
    for i in range(N):
        ip = (i + 1) % N
        im = (i - 1) % N

        # Upwind advection
        if U > 0:
            dudx = (u[i] - u[im]) / dx
        else:
            dudx = (u[ip] - u[i]) / dx

        # Diffusion
        d2udx2 = (u[ip] - 2*u[i] + u[im]) / dx**2

        # Update rule
        u_new[i] = u[i] - U*dt*dudx + D*dt*d2udx2

    return u_new

# --- Time stepping ---
for _ in range(steps):
    u = step(u)

print("Final solution u:", u)
plt.plot(x, u, marker="o")
plt.title("1D Advection–Diffusion after {} steps".format(steps))
plt.show()

