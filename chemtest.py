from fenics import *
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from matplotlib import cm


beta = 1e-1

errorsy = []
errorsp = []
errorsu = []
Mvec = np.array([32,64,128])

for M in Mvec:
    print("\nM =", M)
    
    mesh = UnitSquareMesh(M-1, M-1)
    V = FunctionSpace(mesh, "CG", 1)
    
    ut = TrialFunction(V)
    v = TestFunction(V)

    # ------------------------------------------------------------------
    # Boundary markers
    # ------------------------------------------------------------------

    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim()-1, 0)

    class EastWest(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and (near(x[0], 0.0) or near(x[0], 1.0))

    class NorthSouth(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and (near(x[1], 0.0) or near(x[1], 1.0))

    EastWest().mark(boundaries, 1)
    NorthSouth().mark(boundaries, 2)

    ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

    boundary_dofs = DirichletBC(V, Constant(0.0), "near(x[0],0) || near(x[0],1)").get_boundary_values()
    boundary_dofs = np.array(list(boundary_dofs.keys()), dtype=int)
    
    n = V.dim()
    n_u = len(boundary_dofs)
    
    bc = DirichletBC(V, Constant(0.0), boundaries, 2)

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    yhat_expr = Expression(
        "-beta*pi*pi*pi*sin(pi*x[1]) + sin(pi*x[0])*sin(pi*x[1])",
        degree=6,
        beta=beta
    )

    f_expr = Expression(
        "2*pi*pi*sin(pi*x[0])*sin(pi*x[1])",
        degree=6
    )

    y_exact_expr = Expression(
        "sin(pi*x[0])*sin(pi*x[1])",
        degree=6
    )

    p_exact_expr = Expression(
        "-alpha*pi*sin(pi*x[1])",
        degree=6,
        alpha=beta
    )

    u_exact_expr = Expression(
        "sin(pi*x[1]) * (-pi)",
        degree=6
    )

    y_ex = interpolate(y_exact_expr, V)
    p_ex = interpolate(p_exact_expr, V)
    u_ex = interpolate(u_exact_expr, V)

    yhat = interpolate(yhat_expr, V)
    f = interpolate(f_expr, V)
    
    # --------------------------------------------------------------
    # Matrices and rhs
    # --------------------------------------------------------------
    
    q11 = as_backend_type(assemble(ut*v*dx)).mat()
    Q11 = sp.csr_matrix(q11.getValuesCSR()[::-1], shape=q11.size)
    
    Mg = as_backend_type(assemble(ut*v*ds(1))).mat()
    Mg = sp.csr_matrix(Mg.getValuesCSR()[::-1], shape=Mg.size)[:,boundary_dofs]
    Q22 = beta*Mg[boundary_dofs]
    
    rhs_f = assemble_system(ut*v*dx,f*v*dx,bc)[1]
    
    A, rhs_p = assemble_system(dot(grad(ut), grad(v))*dx,yhat*v*dx,bc)
    Ap = as_backend_type(A).mat()
    Amat = sp.csr_matrix(Ap.getValuesCSR()[::-1], shape=Ap.size)

    # Solve KKT
    
    iter = 0
    maxiter = 100
    tol = 1e-6
    alpha = .5
    
    y = np.zeros(n)
    p = np.zeros(n)
    u = np.zeros(n_u)
    
    while iter < maxiter:
        iter += 1
        print("Newton iteration:", iter)
    
        KKT = sp.bmat([
            [Q11,  None, Amat.T],
            [None, Q22,  -Mg.T ],
            [Amat, -Mg,  None  ]
        ], format="csr")

        rhs = np.concatenate([
            Q11 @ y + Amat.T @ p - rhs_p.get_local(),
            Q22 @ u - Mg.T @ p,
            Amat @ y - Mg @ u - rhs_f.get_local()
        ])
        
        lhs = spla.spsolve(KKT, -rhs)
        
        dyy = lhs[:n]
        duu = lhs[n:n+n_u]
        dpp = lhs[n+n_u:] # dual step
                    
        # Make step
        y = y + alpha * dyy
        p = p + alpha * dpp
        u = u + alpha * duu
    
        adjinf = np.linalg.norm(Q11 @ y + Amat.T @ p - rhs_p.get_local())
        gradinf = np.linalg.norm(Q22 @ u - Mg.T @ p)
        stateinf = np.linalg.norm(Amat @ y - rhs_f.get_local() - Mg @ u)
        print('L2 adjoint eqn:', adjinf)    
        print('L2 gradient eqn:', gradinf)    
        print('L2 state eqn:', stateinf)
        
        if max(adjinf, gradinf, stateinf) < tol:
            print("Converged!")
            break

    # error norms
    
    ysolfunc = Function(V)
    ysolfunc.vector()[:] = y
    psolfunc = Function(V)
    psolfunc.vector()[:] = p
    usolfunc = Function(V)
    ufull = np.zeros(M**2)
    ufull[boundary_dofs] = u
    usolfunc.vector()[:] = ufull

    err_y = errornorm(y_ex, ysolfunc, norm_type="L2") #/ norm(y_ex, "L2")
    err_p = errornorm(p_ex, psolfunc, norm_type="L2") #/ norm(p_ex, "L2")

    err_u = sqrt(
        assemble((usolfunc - u_ex)**2 * ds(1)) #/
        #assemble(u_ex**2 * ds(1))
    )
    print("Error, comp. vs exact solution (FEM L2)")
    print("State   :", err_y)
    print("Adjoint :", err_p)
    print("Control :", err_u)
    
    errorsy.append(err_y)
    errorsp.append(err_p)
    errorsu.append(err_u)
    # if min(err_y,err_p,err_u) < tol:
    #     break

plt.title("Error convergence, exact vs computed solution")
plt.loglog(1/Mvec, errorsy, label="State var")
plt.loglog(1/Mvec, errorsp, label="Adjoint var")
plt.loglog(1/Mvec, errorsu, label="Control var")
plt.loglog(1/Mvec,1/Mvec**2, label="O(1/M^2)", linestyle="--", color="black")
plt.xlabel("1/M")
plt.ylabel("Error")
plt.legend()
plt.show()
# --------------------------------------------------------------
# Plot y
# --------------------------------------------------------------

coordinates = mesh.coordinates()
xx_vec = coordinates[:,0]
yy_vec = coordinates[:,1]
xx = xx_vec.reshape(M,M)
yy = yy_vec.reshape(M,M)
v2d = vertex_to_dof_map(V)
YY = y[v2d].reshape(M,M)
UU = np.zeros(M**2)
UU[boundary_dofs] = u
UU = UU[v2d].reshape(M,M)
PP = p[v2d].reshape(M,M)

fig = plt.figure(figsize=(15, 5))
fig.suptitle('Computed solution', fontsize=16)

# Y
ax = fig.add_subplot(131)
im1 = ax.imshow(YY, cmap='RdBu', origin='lower',
                extent=[xx.min(), xx.max(), yy.min(), yy.max()],
                aspect='auto')
ax.set_title('State y')
ax.set_xlabel('x')
ax.set_ylabel('y')
fig.colorbar(im1, ax=ax)

# U
ax = fig.add_subplot(132)
im2 = ax.imshow(UU, cmap='RdBu', origin='lower',
                extent=[xx.min(), xx.max(), yy.min(), yy.max()],
                aspect='auto')
ax.set_title('Control u')
ax.set_xlabel('x')
ax.set_ylabel('y')
fig.colorbar(im2, ax=ax)

# P
ax = fig.add_subplot(133)
im3 = ax.imshow(PP, cmap='RdBu', origin='lower',
                extent=[xx.min(), xx.max(), yy.min(), yy.max()],
                aspect='auto')
ax.set_title('Adjoint p')
ax.set_xlabel('x')
ax.set_ylabel('y')
fig.colorbar(im3, ax=ax)

plt.tight_layout()
plt.show()

