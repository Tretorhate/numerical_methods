import numpy as np
from scipy.linalg import solve_banded

# Parameters
L = 1.0
alpha = 0.01
N = 50
dx = L / (N - 1)
dt = 0.005
x = np.linspace(0, L, N)
r = alpha * dt / (dx**2)

def analytical_solution(x, t):
    return np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t)

def explicit_scheme(N, dx, dt, alpha, t_final):
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        T_new = T.copy()
        for i in range(1, N-1):
            T_new[i] = T[i] + r * (T[i+1] - 2*T[i] + T[i-1])
        T_new[0] = 0
        T_new[-1] = 0
        T = T_new
    
    return x, T

def implicit_scheme(N, dx, dt, alpha, t_final):
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        ab = np.zeros((3, N))
        ab[0, 1:] = -r
        ab[1, :] = 1 + 2*r
        ab[2, :-1] = -r
        
        ab[1, 0] = 1
        ab[0, 1] = 0
        ab[1, -1] = 1
        ab[2, -2] = 0
        
        T = solve_banded((1, 1), ab, T)
        T[0] = 0
        T[-1] = 0
    
    return x, T

def crank_nicolson_scheme(N, dx, dt, alpha, t_final):
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    T = np.sin(np.pi * x)
    n_steps = int(t_final / dt)
    
    for n in range(n_steps):
        b = T.copy()
        for i in range(1, N-1):
            b[i] = T[i] + 0.5*r*(T[i+1] - 2*T[i] + T[i-1])
        
        ab = np.zeros((3, N))
        ab[0, 1:] = -0.5*r
        ab[1, :] = 1 + r
        ab[2, :-1] = -0.5*r
        
        ab[1, 0] = 1
        ab[0, 1] = 0
        ab[1, -1] = 1
        ab[2, -2] = 0
        b[0] = 0
        b[-1] = 0
        
        T = solve_banded((1, 1), ab, b)
        T[0] = 0
        T[-1] = 0
    
    return x, T

def dufort_frankel_scheme(N, dx, dt, alpha, t_final):
    r = alpha * dt / (dx**2)
    x = np.linspace(0, L, N)
    
    T_old = np.sin(np.pi * x)
    
    T_current = T_old.copy()
    for i in range(1, N-1):
        T_current[i] = T_old[i] + r * (T_old[i+1] - 2*T_old[i] + T_old[i-1])
    T_current[0] = 0
    T_current[-1] = 0
    
    n_steps = int(t_final / dt)
    
    for n in range(1, n_steps):
        T_new = np.zeros(N)
        
        for i in range(1, N-1):
            numerator = (1 - 2*r) * T_old[i] + 2*r * (T_current[i+1] + T_current[i-1])
            T_new[i] = numerator / (1 + 2*r)
        
        T_new[0] = 0
        T_new[-1] = 0
        
        T_old = T_current.copy()
        T_current = T_new.copy()
    
    return x, T_current

# Methods dictionary
methods = {
    'Explicit': explicit_scheme,
    'Implicit': implicit_scheme,
    'Crank-Nicolson': crank_nicolson_scheme,
    'DuFort-Frankel': dufort_frankel_scheme
}

# Error analysis
t_final = 1.0
T_analytical = analytical_solution(x, t_final)
errors = {}
for method_name, method_func in methods.items():
    x_num, T_num = method_func(N, dx, dt, alpha, t_final)
    L2_error = np.sqrt(np.sum((T_num - T_analytical)**2) * dx)
    errors[method_name] = L2_error

print("L2 Errors at t = 1.0s:")
for method_name, error in errors.items():
    print(f"{method_name}: {error:.6e}")
