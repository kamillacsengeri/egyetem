import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

print("                         _                  _                             _____ ")
print("                        | |                (_)                         _ |____ |")
print("  ___  _ __ ___   __ _  | | ____ _  ___ _____   _   ___      ___   _  (_)    / /")
print(" / _ \| '_ ` _ \ / _` | | |/ / _` |/ _ \_  / | | | | \ \ /\ / / | | |        \ \ ")
print("| (_) | | | | | | (_| | |   < (_| | (_) / /| | | |_| |\ V  V /| |_| |  _ .___/ /")
print(" \___/|_| |_| |_|\__, | |_|\_\__,_|\___/___|_|  \__,_| \_/\_/  \__,_| (_) ____/ ")
print("                  __/ |                                                        ")                                                        
print("                 |___/                                                         ")

#parameters
g = 9.81
m1 = 10.0
m2 = 2.0
l1 = 5.0
l2 = 1.0

def double_pendulum(t, y):
    theta1, omega1, theta2, omega2 = y

    delta = theta2 - theta1

    den1 = (m1 + m2)*l1 - m2*l1*np.cos(delta)**2 #energy
    den2 = (l2/l1)*den1

    domega1 = (
        m2*l1*omega1**2*np.sin(delta)*np.cos(delta)
        + m2*g*np.sin(theta2)*np.cos(delta)
        + m2*l2*omega2**2*np.sin(delta)
        - (m1 + m2)*g*np.sin(theta1)
    ) / den1

    domega2 = (
        -m2*l2*omega2**2*np.sin(delta)*np.cos(delta)
        + (m1 + m2)*(g*np.sin(theta1)*np.cos(delta)
        - l1*omega1**2*np.sin(delta)
        - g*np.sin(theta2))
    ) / den2

    return [omega1, domega1, omega2, domega2]

#input parameters of the szimjulésön
y0 = [1.0, 0.0, 1.5, 0.0]

#time range
t_span = (0, 200)
t_eval = np.linspace(*t_span, 200000)

sol = solve_ivp(double_pendulum, t_span, y0, t_eval=t_eval)

#poincare
theta1 = sol.y[0]
omega1 = sol.y[1]
theta2 = sol.y[2]
omega2 = sol.y[3]

p_theta1 = []
p_omega1 = []

for i in range(1, len(theta2)):
    if theta2[i-1] < 0 and theta2[i] >= 0 and omega2[i] > 0:
        p_theta1.append(theta1[i])
        p_omega1.append(omega1[i])

#plotting. scheming even
plt.figure(figsize=(6,6))
plt.scatter(p_theta1, p_omega1, s=10, color="mediumvioletred")
plt.xlabel(r'$\theta_1$')
plt.ylabel(r'$\omega_1$')
plt.title('Poincaré map (double pendulum)')
plt.grid(True)
#plt.show()
plt.savefig("poincare.pdf")

#phase space
plt.figure(figsize=(6,6))
plt.plot(theta1, omega1, lw=0.5, color="mediumvioletred")
plt.xlabel(r'$\theta_1$')
plt.ylabel(r'$\omega_1$')
plt.title(r'Phase space ($\Theta_1, \omega_1$)')
plt.grid()
plt.savefig("phasespace_11.pdf")

#phase space
plt.figure(figsize=(6,6))
plt.plot(theta2, omega2, lw=0.5, color="mediumvioletred")
plt.xlabel(r'$\theta_2$')
plt.ylabel(r'$\omega_2$')
plt.title(r'Phase space ($\Theta_2, \omega_2$)')
plt.grid()
plt.savefig("phasespace_22.pdf")

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(7,6))
ax = fig.add_subplot(111, projection='3d')

ax.plot(theta1, omega1, theta2, lw=0.3, color="mediumvioletred")

ax.set_xlabel(r'$\theta_1$')
ax.set_ylabel(r'$\omega_1$')
ax.set_zlabel(r'$\theta_2$')
ax.set_title('3D phase space projection')

plt.figure(figsize=(6,6))
sc = plt.scatter(theta1, omega1, c=omega2, s=1, cmap='plasma')

plt.xlabel(r'$\theta_1$')
plt.ylabel(r'$\omega_1$')
plt.title('Fázistér, $\omega_2$ (ca. 2026, utólag színezett)')
plt.colorbar(sc, label=r'$\omega_2$')
plt.savefig("fazisterszines.pdf")

plt.show()
