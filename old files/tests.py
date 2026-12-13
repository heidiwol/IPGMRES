import numpy as np
import scipy.sparse as sp
np.set_printoptions(precision=2)
# grid sizes
Nx, Ny, Nt = 2, 2, 2
h, kappa, dt = 1.0/(Nx+1), 1.0, 1.0/(Nt+1)

# 1D FD Laplacians
Lx = sp.diags([1, -2, 1], [-1, 0, 1], shape=(Nx, Nx)) #/ h**2
Ly = sp.diags([1, -2, 1], [-1, 0, 1], shape=(Ny, Ny)) #/ h**2

# 2D Laplacian
L2D = sp.kron(sp.eye(Ny), Lx) + sp.kron(Ly, sp.eye(Nx))  # size Nx*Ny x Nx*Ny

# Backward Euler time difference
D_t = sp.diags([-1, 1], [-1, 0], shape=(Nt, Nt)) #/ dt

# All-at-once space-time matrix
# At = sp.kron(sp.eye(Nt), -kappa*L2D) + sp.kron(D_t, sp.eye(Nx*Ny))
At = sp.kron(sp.eye(Nt), -kappa*Lx) + sp.kron(D_t, sp.eye(Nx))

print(At.todense())

# print(sp.linalg.spsolve(At,np.random.random(Nx*Ny*Nt)))
print(np.linalg.eigvals(At.todense()))
