import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def obj(x,c,Q,mu,u_a,u_b,A,b,bmerit=0.0):
    m = int(len(x)/2)
    u = x[m:]
    
    f = c.T @ x + 0.5*x.T @ Q @ x - mu*np.sum(np.log(u - u_a) + np.log(u_b - u))
                                              
    if abs(bmerit) > 1e-10:
        f += bmerit/2*np.linalg.norm(b - A @ x)**2
    return f
    
def del_f(x,c,Q,mu,u_a,u_b,A,b,bmerit=0.0):
    m = int(len(x)/2)
    u = x[m:]
    z_vec = np.concatenate((np.zeros(m), mu/(u - u_a) - mu/(u_b - u)))
    f = (c + Q @ x - z_vec).T
    if abs(bmerit) > 1e-10:
        f += - bmerit*(A.T @ (b - A @ x)/np.linalg.norm(b - A @ x)).T
        f += + bmerit*adj.T @ (A @ x - b)
    return f

def linesearch(alpha_x,alpha_s,x,c,Q,mu,u_a,u_b,dx,A,b,bmerit=0.0):
    alpha_max = min(alpha_x,alpha_s)
    # print(alpha_max)
    
    alpha = alpha_max
    alpha_min = alpha_max*1e-3
    obj_0 = obj(x,c,Q,mu,u_a,u_b,A,b,bmerit)
    delta_f_dx = del_f(x,c,Q,mu,u_a,u_b,A,b,bmerit) @ dx
    
    d1 = 1e-4
    d2 = .1
    a_ub_max = alpha_max
    maxiter_ls = 10
    w_lb = 0
    a_ub = a_ub_max
    t = alpha_min
    
    iter_ls = 1
    
    while iter_ls < maxiter_ls and a_ub - w_lb > 1e-5:
        A_t = obj(x + t*dx,c,Q,mu,u_a,u_b,A,b,bmerit) <= obj_0 + d1*t*delta_f_dx # upper bd
        W_t = del_f(x + t*dx,c,Q,mu,u_a,u_b,A,b,bmerit) @ dx >= d2*delta_f_dx         # lower bd
        if not A_t:
            a_ub = t
        elif not W_t:
            w_lb = t
        else:
            break
        
        t = (w_lb + a_ub)/2
        
        iter_ls += 1
        
        if t < alpha_min or t > alpha_max:
            # print('ls bdy reached')
            break
    
    alpha = np.clip(t, alpha_min, alpha_max)
            
    return alpha

def get_alpha(x,s,dx,ds,m,rho,u_a,u_b,c,Q,mu,A,b,bmerit=0.0,alphatype=None):
    u = x[m:]
    # Determine primal and dual step lengths
    alpha_12 = -1/min(np.append(-np.divide(dx[m:], u - u_a) + 1e-15,-1))
    alpha_22 = -1/min(np.append(np.divide(dx[m:], u_b - u) + 1e-15,-1))
    alphamax_x2 = min(alpha_12,alpha_22)
    alphamax_s1 = -1/min(np.append(np.divide(ds, s) + 1e-15,-1))

    alpha_x = rho * alphamax_x2
    alpha_s = rho * alphamax_s1

    if alphatype is not None:
        alpha = linesearch(alpha_x,alpha_s,x,c,Q,mu,u_a,u_b,dx,A,b,bmerit)
        alpha_x = alpha
        alpha_s = alpha
    
    return alpha_x, alpha_s

_NoValue = object()

_coerce_rules = {('f','f'):'f', ('f','d'):'d', ('f','F'):'F',
                 ('f','D'):'D', ('d','f'):'d', ('d','d'):'d',
                 ('d','F'):'D', ('d','D'):'D', ('F','f'):'F',
                 ('F','d'):'D', ('F','F'):'F', ('F','D'):'D',
                 ('D','f'):'D', ('D','d'):'D', ('D','F'):'D',
                 ('D','D'):'D'}

def _coerce(x,y):
    if x not in 'fdFD':
        x = 'd'
    if y not in 'fdFD':
        y = 'd'
    return _coerce_rules[x,y]

def make_system(A, M, x0, b):
    """Make a linear system Ax=b (coherent with SciPy, no deprecated API)."""

    # Keep original A so we can check for psolve / rpsolve
    A_ = A
    A = spla.aslinearoperator(A)

    if A.shape[0] != A.shape[1]:
        raise ValueError(f"expected square matrix, but got shape={A.shape}")

    N = A.shape[0]

    # ---- process b ----
    b = np.asanyarray(b)
    if b.shape not in [(N,), (N, 1)]:
        raise ValueError(f"shapes of A {A.shape} and b {b.shape} are incompatible")

    if b.dtype.char not in 'fdFD':
        b = b.astype('d')

    # ---- determine dtype for x ----
    if hasattr(A, "dtype"):
        xtype = A.dtype.char
    else:
        xtype = A.matvec(b).dtype.char

    xtype = _coerce(xtype, b.dtype.char)

    # cast b
    b = np.asarray(b, dtype=xtype).ravel()

    # ---- process preconditioner ----
    if M is None:
        # Try optional user-provided solves
        psolve = getattr(A_, "psolve", None)
        rpsolve = getattr(A_, "rpsolve", None)

        # Default is identity
        if psolve is None:
            psolve = lambda x: x
        if rpsolve is None:
            rpsolve = lambda x: x

        M = spla.LinearOperator(
            A.shape,
            matvec=psolve,
            rmatvec=rpsolve,
            dtype=A.dtype
        )

    else:
        M = spla.aslinearoperator(M)
        if M.shape != A.shape:
            raise ValueError("matrix and preconditioner have different shapes")

    # ---- initial guess ----
    if x0 is None:
        x = np.zeros(N, dtype=xtype)

    elif isinstance(x0, str):
        if x0 == "Mb":
            x = M.matvec(b.copy())
        else:
            raise ValueError(f"unknown x0 directive {x0!r}")

    else:
        x = np.asarray(x0, dtype=xtype)
        if x.shape not in [(N,), (N, 1)]:
            raise ValueError(f"shapes of A {A.shape} and x0 {x.shape} are incompatible")
        x = x.ravel()

    return A, M, x, b


def _get_atol_rtol(name, b_norm, atol=0., rtol=1e-5):
    """
    A helper function to handle tolerance normalization
    """
    if atol == 'legacy' or atol is None or atol < 0:
        msg = (f"'scipy.sparse.linalg.{name}' called with invalid `atol`={atol}; "
               "if set, `atol` must be a real, non-negative number.")
        raise ValueError(msg)

    atol = max(float(atol), float(rtol) * float(b_norm))

    return atol, rtol


def ipgmres(A, b, A_pde,Q,Thetainvmat,b_pde,theta_inv,r_P,r_D,r_mu,x_bar,s_bar,rho,u_a,u_b, cobj,mu,sigmamin,sigmamax,tol_new,alphatype,
          x0=None, *, rtol=1e-5, atol=0., restart=20, maxiter=500, M=None):
    '''Iterative solver for IPM linear systems. Returns the solution and IPM quantities.
    Input:
    A: linear operator for the KKT system
    b: RHS of the KKT system
    A_pde: the PDE constraint matrix
    Q: the Hessian of the Lagrangian w.r.t. the primal variables
    Thetainvmat: the matrix Theta^{-1} in the IPM system
    b_pde: the RHS of the PDE constraint
    
    theta_inv: the vector of the diagonal entries of Theta^{-1}
    r_P: the primal residual of the KKT system
    r_D: the dual residual of the KKT system
    r_mu: the complementarity residual of the KKT system
    x_bar: the current primal variable values
    s_bar: the current dual variable values
    rho: the fraction to boundary parameter for the IPM step
    u_a: the lower bounds on the primal variables
    u_b: the upper bounds on the primal variables
       + Step size parameters
    '''
    

    A, M, x, b = make_system(A, M, x0, b)
    matvec = A.matvec
    psolve = M.matvec
    n = len(b)
    bnrm2 = np.linalg.norm(b)

    atol, _ = _get_atol_rtol('gmres', bnrm2, atol, rtol)

    if bnrm2 == 0:
        return b, 0

    eps = np.finfo(x.dtype.char).eps

    dotprod = np.vdot if np.iscomplexobj(x) else np.dot

    Mb_nrm2 = np.linalg.norm(psolve(b))

    # ====================================================
    # =========== Tolerance control from gh-8400 =========
    # ====================================================
    # Tolerance passed to GMRESREVCOM applies to the inner
    # iteration and deals with the left-preconditioned
    # residual.
    ptol_max_factor = 1.
    ptol = Mb_nrm2 * min(ptol_max_factor, atol / bnrm2)
    # print('ptol',ptol)
    presid = 0.
    # ====================================================
    lartg = get_lapack_funcs('lartg', dtype=x.dtype)

    # allocate internal variables
    v = np.empty([restart+1, n], dtype=x.dtype)
    h = np.zeros([restart, restart+1], dtype=x.dtype)
    givens = np.zeros([restart, 2], dtype=x.dtype)

    # legacy iteration count
    inner_iter = 0
    
    # initialize IPM quantities -------------------------------------------------------------------------------
    m = A_pde.shape[0] # number of constraints
    xi = 0.0
    Ax = 0.0
    n_p = A_pde.shape[1] # number of primal var
    numbnds = r_mu.shape[0]
    
    u = x_bar[m:]
    zetaa = r_mu[:m]/(u - u_a)
    zetab = r_mu[m:]/(u_b - u)
    thetaa = theta_inv[:m]
    thetab = theta_inv[m:]
    
    mu0 = mu
    pinf0 = np.linalg.norm(r_P)
    dinf0 = np.linalg.norm(r_D)
    
    # zvs = np.zeros((restart+1,6*m))
    # avs = np.zeros((restart+1,n))
    itn = 0
    
    r = b - Ax if x.any() else b.copy()
    if np.linalg.norm(r) < atol:  # Are we done?
        return x, 0
    

    for iteration in range(maxiter):
        
        # yt = np.zeros(restart, dtype=x.dtype)
        # ------------------------------------------------------------------------------------------------------------
        
        v[0, :] = psolve(r)
        tmp = np.linalg.norm(v[0, :])
        v[0, :] *= (1 / tmp)
        # RHS of the Hessenberg problem
        S = np.zeros(restart+1, dtype=x.dtype)
        S[0] = tmp

        breakdown = False
        
        for col in range(restart):
            # av, zv = _byprods1(v[col, :],A1,A2,B1,B2,D_bnds,m,n_p) # --------------------------------------------- new
            # zvs[col,:] = zv
            # avs[col,:] = av
            av = matvec(v[col, :])
            
            w = psolve(av)
            # print('av and av byproduct differ by', np.linalg.norm(w - psolve(avvv))/np.linalg.norm(w))

            # Modified Gram-Schmidt
            h0 = np.linalg.norm(w)
            for k in range(col+1):
                tmp = dotprod(v[k, :], w)
                h[col, k] = tmp
                w -= tmp*v[k, :]

            h1 = np.linalg.norm(w)
            h[col, col + 1] = h1
            v[col + 1, :] = w[:]

            # Exact solution indicator
            if h1 <= eps*h0:
                h[col, col + 1] = 0
                breakdown = True
            else:
                v[col + 1, :] *= (1 / h1)

            # apply past Givens rotations to current h column
            for k in range(col):
                c, s = givens[k, 0], givens[k, 1]
                n0, n1 = h[col, [k, k+1]]
                h[col, [k, k + 1]] = [c*n0 + s*n1, -s.conj()*n0 + c*n1]

            # get and apply current rotation to h and S
            c, s, mag = lartg(h[col, col], h[col, col+1])
            givens[col, :] = [c, s]
            h[col, [col, col+1]] = mag, 0

            # S[col+1] component is always 0
            tmp = -np.conjugate(s)*S[col]
            S[[col, col + 1]] = [c*S[col], tmp]
            presid = np.abs(tmp)
            inner_iter += 1
            

            # ------------------------------------------------------------------
            if presid <= ptol or breakdown or inner_iter > maxiter: # “Stop the current GMRES inner iteration if the preconditioned residual is small enough, or if Arnoldi cannot continue.”
                break

        # Solve h(col, col) upper triangular system and allow pseudo-solve
        # singular cases as in (but without the f2py copies):
        # y = trsv(h[:col+1, :col+1].T, S[:col+1])

        if h[col, col] == 0:
            S[col] = 0

        y = np.zeros([col+1], dtype=x.dtype)
        y[:] = S[:col+1]
        for k in range(col, 0, -1):
            if y[k] != 0:
                y[k] /= h[k, k]
                tmp = y[k]
                y[:k] -= tmp*h[k, :k]
        if y[0] != 0:
            y[0] /= h[0, 0]
        
        # y = yt[:col+1]
        # print(y)

        x += y @ v[:col+1, :]
        
        # NEW ------------------------------------------------------------------
        itn += col+1
        
        # Axnew, xinew = _byprods2(y,zvs[:col+1,:],m)
        
        xi = np.concatenate((Q @ x[:n_p],A_pde.T @ x[n_p:],A_pde @ x[:n_p],Thetainvmat @ x[:n_p])) # should be made a byproduct
        # xi += xinew
        
        
        # xi += y @ zvs[:col+1, :]
        
        du = x[m:n_p]
        dz_a = zetaa - thetaa * du
        dz_b = zetab + thetab * du
        ds = np.concatenate((dz_a,dz_b))
        
        if iteration > 0:
            sigma = max(1 - alpha_x, 1 - alpha_s)**3
            sigma = min(sigma, sigmamax)
            sigma = max(sigma, sigmamin)
            
            mu = sigma*mu0
        
        alpha_x, alpha_s = get_alpha(x_bar,s_bar,x[:n_p],ds,m,rho,u_a,u_b,cobj,Q,mu,A_pde,b_pde,alphatype=alphatype) # replace with your own
        
        xi_Q = xi[:n_p]      # n_p
        xi_adj = xi[n_p:2*n_p]  # n_p
        xi_x = xi[2*n_p:2*n_p+m] # m
        # print('xi norm', np.linalg.norm(xi))
        z_a = s_bar[:m]
        z_b = s_bar[m:]
        dz = np.concatenate((np.zeros(m), dz_a - dz_b))
        
        p_inf = np.linalg.norm(-r_P + alpha_x*xi_x)
        d_inf = np.linalg.norm(-r_D + alpha_s*(xi_adj - dz) + alpha_x*xi_Q)
        mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/numbnds
        # print(u/du)
        
        # Ax += Axnew
        # Ax += y @ avs[:col+1, :]
        
        # r = b - Ax
        r = b - matvec(x)
        
        # ------------------------------------------------------------------------------
        
        rnorm = np.linalg.norm(r)
        print(rnorm)#, np.linalg.norm(r2))
        if (p_inf < tol_new*pinf0 and d_inf < tol_new*dinf0) or mu < mu0:
            # print('new stopping in iter',iteration+1, col+1)
            break

        if rnorm <= atol:
            break
        elif breakdown:
            # Reached breakdown (= exact solution), but the external
            # tolerance check failed. Bail out with failure.
            print('GMRES breakdown without meeting tolerance')
            break
        elif presid <= ptol:
            # Inner loop passed but outer didn't
            ptol_max_factor = max(eps, 0.25 * ptol_max_factor)
        else:
            ptol_max_factor = min(1.0, 1.5 * ptol_max_factor)

        ptol = presid * min(ptol_max_factor, atol / rnorm)

    # info = 0 if (rnorm <= atol) else maxiter
    
    # NEW -------------------------------------------------------------------------------
    mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/numbnds
    
    return x, ds, p_inf, d_inf, mu, alpha_x, alpha_s, itn