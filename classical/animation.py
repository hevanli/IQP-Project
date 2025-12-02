import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- Grid setup ---
N = 16
L = 0.5
dx = 2 * L / N
x = np.linspace(-L, L, N, endpoint=False)

# --- Physical parameters ---
v = 5.0       # advection speed
D = 0.5      # diffusion coefficient
dt = 0.001    # timestep
steps = 200   # number of time steps in animation

# Stability note:
# For diffusion: D dt / dx^2 < 1/2  → OK here.

# --- Initial condition: discrete delta ---
c = np.zeros(N)
c[N//2] = 1.0 # normalized discrete spike


# --- Time evolution (1 step) ---
def step(u):
    cn = c.copy()

    # periodic boundaries (wrap-around indexing)
    c_ip1 = np.roll(c, -1)
    c_im1 = np.roll(c, 1)

    # advection: upwind scheme (v > 0)
    adv = -v * (c - c_im1) / dx

    # diffusion: central second derivative
    diff = D * (c_ip1 - 2*u + c_im1) / dx**2

    return cn + dt * (adv + diff)


# --- Animation setup ---
fig, ax = plt.subplots()
line, = ax.plot(x, c, marker='o')
ax.set_ylim(0, np.max(c) * 1.2)
ax.set_xlabel("x")
ax.set_ylabel("u(x,t)")
ax.set_title("1D Advection–Diffusion (N=16)")

# --- Animation update function ---
def update(frame, c):
    #global c
    c[:] = step(c)
    line.set_ydata(c)

    time = frame*dt
    ax.set_title(f"t = {time:.3f}")
    return line

ani = FuncAnimation(
        fig, 
        update, 
        fargs=(c,), 
        frames=steps, 
        interval=30, 
        repeat=False
    )
#ani = FuncAnimation(fig, update, fargs=(c,), frames=steps, interval=30)
plt.show()
