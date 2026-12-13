# python3 -u ipgmres_time.py

from __future__ import print_function
from ast import Expression

from sympy import interpolate
from fenics import *
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import time
import matplotlib.pyplot as plt
# from matplotlib import cm
# from mpl_toolkits.mplot3d import Axes3D

import warnings
from scipy.linalg import get_lapack_funcs
# from collections import deque
import sys
import pyamg
# conda activate fenicsproject
# conda install pyamg

# print('passed imports')

class iter_counter(object): # code source: https://stackoverflow.com/questions/33512081/getting-the-number-of-iterations-of-scipys-gmres-iterative-method and https://stackoverflow.com/questions/42228416/gmres-residual-plotting
    def __init__(self, disp=True):
        self._disp = disp
        self.niter = 0
    def __call__(self, x=None):
        self.niter += 1
        if self._disp and not self.niter % 10:
            print('total inner', self.niter)
            
class Timer(object):
    def tik(self):
        self.tstart = time.time()

    def tok(self): # type, value, traceback
        print('Elapsed: %s' % (time.time() - self.tstart))

tim = Timer()
# tim.tik()
# tim.tok()

def d(y,c_NL=1/3):
    return -y + c_NL*y**3

def d_prime(y,c_NL=1/3):
    return -1 + 3*c_NL*y**2

def d_dblprime(y,c_NL=1/3):
    return 3*c_NL*2*y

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
    s_lo = u - u_a          # > 0
    s_hi = u_b - u          # > 0
    du   = dx[m:]

    # lower bound: limited by entries with du < 0
    alpha_lo = -1/min(np.append( du/s_lo, -1))
    # upper bound: limited by entries with du > 0
    alpha_hi = -1/min(np.append(-du/s_hi, -1))
    # Determine primal and dual step lengths
    # alpha_12 = -1/min(np.append(-np.divide(dx[m:], u - u_a) + 1e-15,-1))
    # alpha_22 = -1/min(np.append(np.divide(dx[m:], u_b - u) + 1e-15,-1))
    alphamax_x2 = min(alpha_hi,alpha_lo)
    alphamax_s1 = -1/min(np.append(np.divide(ds, s) + 1e-15,-1))
    # print('alphamax_s1',alphamax_s1)
    
    

    
    alpha_x = rho * alphamax_x2
    alpha_s = rho * alphamax_s1

    if alphatype is not None:
        alpha = linesearch(alpha_x,alpha_s,x,c,Q,mu,u_a,u_b,dx,A,b,bmerit)
        alpha_x = alpha
        alpha_s = alpha
    
    return alpha_x, alpha_s

# minres funcs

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

def _byprods1(v,A1,A2,B1,B2,D_bnds,m,n_p):
    
    y = np.zeros(3*m)
    
    v1 = v[:m]
    v2 = v[m:n_p]
    v3 = v[n_p:]
    # zv = np.concatenate((Q @ v1,A_pde @ v1,A_pde.T @ v2))
    
    q1 = A1 @ v1
    q2 = A2 @ v2
    xiP = B1 @ v1 + B2 @ v2
    xiphi1 = B1.T @ v3
    xiphi2 = B2.T @ v3
    Dbnsv2 = D_bnds @ v2
    # xiphi = np.concatenate((xiphi1, xiphi2))
    
    # zv = np.concatenate((xiQ,xiP,xiphi1,xiphi2))
    zv = np.concatenate((q1,q2,xiphi1,xiphi2,xiP,Dbnsv2))
    
    y[:m] = q1 + xiphi1
    y[m:n_p] = q2 + Dbnsv2 + xiphi2
    y[n_p:] = xiP
    
    return y, zv

def _byprods2(y,zvs,m):
    
    # D_bndsatv2 is a matrix size (col,m)
    # col = zvs.shape[0]
    
    # computes     
    # y @ avs  with  y @ zvs  as a byproduct
    
    # xnew = np.zeros(3*m)#y @ v[:col+1,:]
    # Axmat = np.empty((col,3*m))#y @ avs[:col+1,:]
    Axnew = np.empty(3*m)
    
    # ximat = zvs * y[:,None]
    
    # xinew = np.sum(ximat,axis=0)    
    
    xinew = y @ zvs
    
    # zv = np.concatenate((q1,q2,xiphi1,xiphi2,xiP))
    
    # Axmat[:,:m] = ximat[:,:m] + ximat[:,2*m:3*m]
    # Axmat[:,m:2*m] = ximat[:,m:2*m] + ximat[:,5*m:] + ximat[:,3*m:4*m]
    # Axmat[:,2*m:] = ximat[:,4*m:5*m]
    
    # Axnew = np.sum(Axmat, axis=0)
    
    Axnew[:m] = xinew[:m] + xinew[2*m:3*m]
    Axnew[m:2*m] = xinew[m:2*m] + xinew[5*m:] + xinew[3*m:4*m]
    Axnew[2*m:] = xinew[4*m:5*m]
    
    return Axnew, xinew

def ipgmres(A, b, A_pde,Q,A1,A2,B1,B2,D_bnds,b_pde,theta_inv,r_P,r_D,r_mu,x_bar,s_bar,rho,u_a,u_b,cobj,mu,sigmamin,sigmamax,tol_new,alphatype,
          x0=None, *, rtol=1e-5, atol=0., restart=20, maxiter=500, M=None):

    A, M, x, b = make_system(A, M, x0, b)
    # matvec = A.matvec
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
    m = A1.shape[0] # number of constraints
    xi = 0.0
    Ax = 0.0
    n_p = 2*m # number of primal var
    
    u = x_bar[m:]
    zetaa = r_mu[:m]/(u - u_a)
    zetab = r_mu[m:]/(u_b - u)
    thetaa = theta_inv[:m]
    thetab = theta_inv[m:]
    
    mu0 = mu
    pinf0 = np.linalg.norm(r_P)
    dinf0 = np.linalg.norm(r_D)
    
    zvs = np.zeros((restart+1,6*m))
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
            av, zv = _byprods1(v[col, :],A1,A2,B1,B2,D_bnds,m,n_p) # --------------------------------------------- new
            zvs[col,:] = zv
            # avs[col,:] = av
            # av = matvec(v[col, :])
            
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
            if inner_iter == maxiter:
                # print('max inner iter')
                break
            if presid <= ptol or breakdown: # “Stop the current GMRES inner iteration if the preconditioned residual is small enough, or if Arnoldi cannot continue.”
                # print(presid <= ptol,breakdown)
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
        
        Axnew, xinew = _byprods2(y,zvs[:col+1,:],m)
        xi += xinew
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
        
        alpha_x, alpha_s = get_alpha(x_bar,s_bar,x[:n_p],ds,m,rho,u_a,u_b,cobj,Q,mu,A_pde,b_pde,alphatype=alphatype)
        
        xi_Q = xi[:n_p]      # n_p
        xi_adj = xi[n_p:2*n_p]  # n_p
        xi_x = xi[2*n_p:2*n_p+m] # m
        z_a = s_bar[:m]
        z_b = s_bar[m:]
        dz = np.concatenate((np.zeros(m), dz_a - dz_b))
        
        p_inf = np.linalg.norm(-r_P + alpha_x*xi_x)
        d_inf = np.linalg.norm(-r_D + alpha_s*(xi_adj - dz) + alpha_x*xi_Q)
        mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m)
        # print(u/du)
        
        Ax += Axnew
        # Ax += y @ avs[:col+1, :]
        
        r = b - Ax
        # r2 = b - matvec(x)
        
        # ------------------------------------------------------------------------------
        
        rnorm = np.linalg.norm(r)
        print('gmres rnorm', rnorm)#, np.linalg.norm(r2))
        if (p_inf < tol_new*pinf0 and d_inf < tol_new*dinf0) or mu < tol_new*mu0:
            # print('new stopping in iter',iteration+1, col+1)
            break
        
        
        # Legacy exit
        if inner_iter == maxiter:
            print('Max total iters reached.')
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
    # mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m)
    
    return x, ds, p_inf, d_inf, mu, alpha_x, alpha_s, itn

def gmres(A, b, x0=None, *, rtol=1e-5, atol=0., restart=None, maxiter=None, M=None,
          callback=None, callback_type=None):
    """
    Solve ``Ax = b`` with the Generalized Minimal RESidual method.

    Parameters
    ----------
    A : {sparse array, ndarray, LinearOperator}
        The real or complex N-by-N matrix of the linear system.
        Alternatively, `A` can be a linear operator which can
        produce ``Ax`` using, e.g.,
        ``scipy.sparse.linalg.LinearOperator``.
    b : ndarray
        Right hand side of the linear system. Has shape (N,) or (N,1).
    x0 : ndarray
        Starting guess for the solution (a vector of zeros by default).
    atol, rtol : float
        Parameters for the convergence test. For convergence,
        ``norm(b - A @ x) <= max(rtol*norm(b), atol)`` should be satisfied.
        The default is ``atol=0.`` and ``rtol=1e-5``.
    restart : int, optional
        Number of iterations between restarts. Larger values increase
        iteration cost, but may be necessary for convergence.
        If omitted, ``min(20, n)`` is used.
    maxiter : int, optional
        Maximum number of iterations (restart cycles).  Iteration will stop
        after maxiter steps even if the specified tolerance has not been
        achieved. See `callback_type`.
    M : {sparse array, ndarray, LinearOperator}
        Inverse of the preconditioner of `A`.  `M` should approximate the
        inverse of `A` and be easy to solve for (see Notes).  Effective
        preconditioning dramatically improves the rate of convergence,
        which implies that fewer iterations are needed to reach a given
        error tolerance.  By default, no preconditioner is used.
        In this implementation, left preconditioning is used,
        and the preconditioned residual is minimized. However, the final
        convergence is tested with respect to the ``b - A @ x`` residual.
    callback : function
        User-supplied function to call after each iteration.  It is called
        as ``callback(args)``, where ``args`` are selected by `callback_type`.
    callback_type : {'x', 'pr_norm', 'legacy'}, optional
        Callback function argument requested:
          - ``x``: current iterate (ndarray), called on every restart
          - ``pr_norm``: relative (preconditioned) residual norm (float),
            called on every inner iteration
          - ``legacy`` (default): same as ``pr_norm``, but also changes the
            meaning of `maxiter` to count inner iterations instead of restart
            cycles.

        This keyword has no effect if `callback` is not set.

    Returns
    -------
    x : ndarray
        The converged solution.
    info : int
        Provides convergence information:
            0  : successful exit
            >0 : convergence to tolerance not achieved, number of iterations

    See Also
    --------
    LinearOperator

    Notes
    -----
    A preconditioner, P, is chosen such that P is close to A but easy to solve
    for. The preconditioner parameter required by this routine is
    ``M = P^-1``. The inverse should preferably not be calculated
    explicitly.  Rather, use the following template to produce M::

      # Construct a linear operator that computes P^-1 @ x.
      import scipy.sparse.linalg as spla
      M_x = lambda x: spla.spsolve(P, x)
      M = spla.LinearOperator((n, n), M_x)

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import csc_array
    >>> from scipy.sparse.linalg import gmres
    >>> A = csc_array([[3, 2, 0], [1, -1, 0], [0, 5, 1]], dtype=float)
    >>> b = np.array([2, 4, -1], dtype=float)
    >>> x, exitCode = gmres(A, b, atol=1e-5)
    >>> print(exitCode)            # 0 indicates successful convergence
    0
    >>> np.allclose(A.dot(x), b)
    True
    """
    if callback is not None and callback_type is None:
        # Warn about 'callback_type' semantic changes.
        # Probably should be removed only in far future, Scipy 2.0 or so.
        msg = ("scipy.sparse.linalg.gmres called without specifying "
               "`callback_type`. The default value will be changed in"
               " a future release. For compatibility, specify a value "
               "for `callback_type` explicitly, e.g., "
               "``gmres(..., callback_type='pr_norm')``, or to retain the "
               "old behavior ``gmres(..., callback_type='legacy')``"
               )
        warnings.warn(msg, category=DeprecationWarning, stacklevel=3)

    if callback_type is None:
        callback_type = 'legacy'

    if callback_type not in ('x', 'pr_norm', 'legacy'):
        raise ValueError(f"Unknown callback_type: {callback_type!r}")

    if callback is None:
        callback_type = None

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

    if maxiter is None:
        maxiter = n*10

    if restart is None:
        restart = 20
    restart = min(restart, n)

    Mb_nrm2 = np.linalg.norm(psolve(b))

    # ====================================================
    # =========== Tolerance control from gh-8400 =========
    # ====================================================
    # Tolerance passed to GMRESREVCOM applies to the inner
    # iteration and deals with the left-preconditioned
    # residual.
    ptol_max_factor = 1.
    ptol = Mb_nrm2 * min(ptol_max_factor, atol / bnrm2)
    print('ptol',ptol)
    presid = 0.
    # ====================================================
    lartg = get_lapack_funcs('lartg', dtype=x.dtype)

    # allocate internal variables
    v = np.empty([restart+1, n], dtype=x.dtype)
    h = np.zeros([restart, restart+1], dtype=x.dtype)
    givens = np.zeros([restart, 2], dtype=x.dtype)

    # legacy iteration count
    inner_iter = 0

    for iteration in range(maxiter):
        if iteration == 0:
            r = b - matvec(x) if x.any() else b.copy()
            if np.linalg.norm(r) < atol:  # Are we done?
                return x, 0

        v[0, :] = psolve(r)
        tmp = np.linalg.norm(v[0, :])
        v[0, :] *= (1 / tmp)
        # RHS of the Hessenberg problem
        S = np.zeros(restart+1, dtype=x.dtype)
        S[0] = tmp

        breakdown = False
        for col in range(restart):
            av = matvec(v[col, :])
            w = psolve(av)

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
            
            # print(presid,ptol,breakdown)

            if callback_type in ('legacy', 'pr_norm'):
                callback(presid / bnrm2)
            # Legacy behavior
            if callback_type == 'legacy' and inner_iter == maxiter:
                break
            if presid <= ptol or breakdown:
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
            
        x += y @ v[:col+1, :]
        
        r = b - matvec(x)
        rnorm = np.linalg.norm(r)
        print(rnorm)

        # Legacy exit
        if callback_type == 'legacy' and inner_iter == maxiter:
            return x, 0 if rnorm <= atol else maxiter

        if callback_type == 'x':
            callback(x)

        if rnorm <= atol:
            break
        elif breakdown:
            # Reached breakdown (= exact solution), but the external
            # tolerance check failed. Bail out with failure.
            break
        elif presid <= ptol:
            # Inner loop passed but outer didn't
            ptol_max_factor = max(eps, 0.25 * ptol_max_factor)
        else:
            ptol_max_factor = min(1.0, 1.5 * ptol_max_factor)

        ptol = presid * min(ptol_max_factor, atol / rnorm)

    info = 0 if (rnorm <= atol) else maxiter
    return x, info

# def prec_new(b,A1,A2,B1,B2,nt,dim_x,Kmats,D_t,vcyc): # sanity check, block triangular preconditioner
#     # B1 = B1hat
#     # A2 = A2hat
    
#     m = A1.shape[0]
#     n = A2.shape[0]
#     b1 = b[:m]
#     b2 = b[m:n+m]
#     b3 = b[n+m:]
#     # print(np.linalg.inv(A1).shape,np.linalg.inv(A2).shape)
#     x3 = spla.spsolve(B1@ np.linalg.inv(A1.toarray()) @ B1.T + B2 @ np.linalg.inv(A2.toarray())@B2.T,b3)
    
#     x2 = spla.spsolve(A2,b2 - B2.T @ x3)
#     x1 = spla.spsolve(A1,b1 - B1.T @ x3)
    
#     return np.concatenate((x1,x2,x3))

def inv_B1(nt,dim_x,Kmats,D_t,onto,vcyc):
    sol = np.empty((nt,dim_x))
    onto = onto.reshape(nt,dim_x)

    # sol[0] = spla.spsolve(Kmats[0],onto[0])
    sol[0] = Kmats[0].solve(onto[0], tol = 0.0, maxiter = vcyc, cycle='V')
    
    for i in range(1,nt):
        # sol[i] = spla.spsolve(Kmats[i],onto[i] + D_t @ sol[i-1])
        sol[i] = Kmats[i].solve(onto[i] + D_t @ sol[i-1], tol = 0.0, maxiter = vcyc, cycle='V')
    return sol.flatten()


def inv_B1T(nt,dim_x,Kmats,D_t,onto,vcyc):
    sol = np.empty((nt,dim_x))
    onto = onto.reshape(nt,dim_x)
    
    # sol[nt-1] = spla.spsolve(Kmats[nt-1],onto[nt-1])
    sol[nt-1] = Kmats[nt-1].solve(onto[nt-1], tol = 0.0, maxiter = vcyc, cycle='V')
    for i in range(nt-1)[::-1]:
        # sol[i] = spla.spsolve(Kmats[i],onto[i] + D_t @ sol[i+1])
        sol[i] = Kmats[i].solve(onto[i] + D_t @ sol[i+1], tol = 0.0, maxiter = vcyc, cycle='V')
    return sol.flatten()


def chebsemi(M, vec_in, Iter, lmin, lmax):
    """
    Chebyshev semi-iteration for M x = vec_in, preconditioned by diag(M).

    lmin, lmax : bounds on the eigenvalues of diag(M)^{-1} M
    """
    if not (sp.isspmatrix_csr(M) or sp.isspmatrix_csc(M)):
        M = M.tocsr()

    ymid = np.zeros_like(vec_in)
    yold = np.zeros_like(vec_in)
    omega = 0.0

    theta = 0.5 * (lmin + lmax)
    rho = (lmax - lmin) / (lmax + lmin)

    Md = theta * M.diagonal()

    for k in range(1, Iter + 1):
        if k == 1:
            omega = 1.0
        elif k == 2:
            omega = 1.0 / (1.0 - rho**2 / 2.0)
        else:
            omega = 1.0 / (1.0 - omega * rho**2 / 4.0)

        r = vec_in - M.dot(ymid)
        z = r / Md
        ynew = omega * (z + ymid - yold) + yold
        yold, ymid = ymid, ynew

    return ymid

def prec_new(b,A1,A2,B1,B2,nt,dim_x,Kmats,D_t,vcyc):
    
    m = A1.shape[0]
    n = A2.shape[0]
    
    # vec = np.ones(m)
    # vec[:-25] =0.0
    # matr = sp.csc_matrix((m,m))
    # matr[-36:,-36:] = np.linalg.inv(B1.toarray()[-36:,-36:])
    # np.savetxt('testy.txt',((B1.T)@(B1+m/2*sp.diags(vec))).toarray()[-2*36:,-2*36:], fmt="%.5f")
    # print(B1@B1.T-B1.T@B1)
    # mat = sp.bmat([[(B1+B1.T)@np.linalg.inv(B2.toarray())@A2@np.linalg.inv(B2.toarray())@(B1+B1.T), None, B1.T],
    #                [None,A2, B2.T],
    #                [None, B2,None]]) #+B1-B1.T@ sp.diags(1/np.diag(B2.toarray())) @A2
    # mat = sp.bmat([[A1, None, B1.T],#+A1@np.linalg.inv(B1.toarray())@B2@np.linalg.inv(A2.toarray())@B2],
    #                [None,A2, None],
    #                [B1,B2,None]])
    # x = spla.spsolve(mat,b)
    
    
    b1 = b[:m]
    b2 = b[m:n+m]
    b3 = b[n+m:]
    
    # x2 = chebsemi(A2,b2,Iter=1,lmin=.5,lmax=2.0)
    # y = -b3 + B2 @ x2
    # z = inv_B1(nt,dim_x,Kmats,D_t,b1-y,vcyc)
    # x3 = inv_B1T(nt,dim_x,Kmats,D_t,y+B1@z,vcyc)
    # x1 = z + x3
    # s = spla.spsolve(B2+1e-10*sp.eye(B2.shape[0]),(A1+B1+B1.T)@x3)
    # x2 = r#-s
    
    xx = np.zeros(3*m)
    
    xx[:m] = inv_B1(nt,dim_x,Kmats,D_t,b3,vcyc)
    xx[n+m:] = inv_B1T(nt,dim_x,Kmats,D_t,b1 - A1 @ xx[:m],vcyc)
    # x2 = spla.spsolve(A2,b2 - B2.T @ y3)
    
    xx[m:n+m] = chebsemi(A2, b2-B2.T@xx[n+m:], Iter=3, lmin=.5, lmax=2.0)
    # z1 = inv_B1(nt,dim_x,Kmats,D_t,B2 @ x2,vcyc)
    # x1 = y1 - z1
    # z2 = inv_B1T(nt,dim_x,Kmats,D_t,A1 @ z1,vcyc)
    # x3 = y3 + z2
    # xx = np.concatenate((y1,x2,y3))
    # print(np.max(spla.eigs(A2)[0]))
    return xx

def Large_LinOpt(S, dim_x,nt,dt,D_t,Kmats,J,Q11s,Q22,Thetavec):
    # define dimensions
    dim = nt*dim_x
    
    # linear operator
    op = np.zeros(3*dim)
    
    # ----------------------------- first timestep ------------------------------------

    n = 0
    Theta = sp.diags(Thetavec[n*dim_x:(n+1)*dim_x])
    
    # top blocks
    op[n*dim_x:(n+1)*dim_x] = Q11s[0] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[2*dim+n*dim_x:2*dim+(n+1)*dim_x]) - D_t.T @ (S[2*dim+(n+1)*dim_x:2*dim+(n+2)*dim_x])
    # middle blocks
    op[dim+n*dim_x:dim+(n+1)*dim_x] = J.T @ (S[2*dim+n*dim_x:2*dim+(n+1)*dim_x]) + (Q22 + Theta) @ S[dim+n*dim_x:dim+(n+1)*dim_x]
    # bottom blocks
    op[2*dim+n*dim_x:2*dim+(n+1)*dim_x] = Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dim_x:dim+(n+1)*dim_x])
    
    # ------------------------------- loop over N -------------------------------------

    for n in range(1,nt-1):
        Theta = sp.diags(Thetavec[n*dim_x:(n+1)*dim_x])
        
        # top blocks
        op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[2*dim+n*dim_x:2*dim+(n+1)*dim_x]) - D_t.T @ (S[2*dim+(n+1)*dim_x : 2*dim+(n+2)*dim_x])
        # middle blocks
        op[dim+n*dim_x:dim+(n+1)*dim_x] = J.T @ (S[2*dim+n*dim_x:2*dim+(n+1)*dim_x]) + (Q22 + Theta) @ S[dim+n*dim_x:dim+(n+1)*dim_x]
        # bottom blocks
        op[2*dim+n*dim_x:2*dim+(n+1)*dim_x] = -D_t @ (S[(n-1)*dim_x:n*dim_x]) + Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dim_x:dim+(n+1)*dim_x])
    
    # ---------------------------- final timestep --------------------------------------

    n = nt-1
    Theta = sp.diags(Thetavec[n*dim_x:(n+1)*dim_x])
    
    # top blocks
    op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[2*dim+n*dim_x:])
    # middle blocks
    op[dim+n*dim_x:dim+(n+1)*dim_x] = J.T @ (S[2*dim+n*dim_x:2*dim+(n+1)*dim_x]) + (.5*Q22 + Theta) @ S[dim+n*dim_x:dim+(n+1)*dim_x]
    # bottom blocks
    op[2*dim+n*dim_x:2*dim+(n+1)*dim_x] = -D_t @ (S[(n-1)*dim_x:n*dim_x]) + Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dim_x:dim+(n+1)*dim_x])
    
    return op

def Large_LinOptalt(S, dim_x,nt,D_t,Kmats,J,Q11s,Q22,Thetavec,ukeep,Jl): # ukeep should be ~condi
    op = Large_LinOpt(S, dim_x,nt,D_t,Kmats,J,Q11s,Q22,Thetavec)
    dimu = np.sum(ukeep)
    dim = nt*dim_x
    opnew = np.zeros(dimu+2*dim)
    opnew[:dim] = op[:dim]
    opnew[dim:dim+dimu] = op[dim:2*dim][ukeep]
    opnew[dim+dimu:] = op[2*dim:] - Jl[~ukeep]@(S[dim:2*dim][~ukeep])
    return opnew


# def Large_LinOptalt(S, dim_x,dimu,ukeep,nt,D_t,Kmats,J,Q11s,Q22,Thetavec): ## ------------- abandon
#     # define dimensions
#     # dim_x has to be 2*M^2
#     dim = nt*dim_x
#     dimut = np.sum(ukeep)
#     # dimut = nt*dimu
    
#     # linear operator
#     op = np.zeros(dimut+2*dim)
    
#     # ----------------------------- first timestep ------------------------------------

#     n = 0
#     dimu = np.sum(ukeep[n*dim_x:(n+1)*dim_x]) # need to save ukeep for each timestep so that at the next ipm iteration we can use the correct dimu for each timestep
#     Theta = sp.diags(Thetavec[n*dimu:(n+1)*dimu])
    
#     # top blocks
#     op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x]) - D_t.T @ (S[dim+dimut+(n+1)*dim_x:dim+dimut+(n+2)*dim_x])
#     # middle blocks
#     op[dim+n*dimu:dim+(n+1)*dimu] = (Q22 + Theta) @ S[dim+n*dimu:dim+(n+1)*dimu] + J.T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x])
#     # bottom blocks
#     op[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x] = Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dimu:dim+(n+1)*dimu])
    
#     # ------------------------------- loop over N -------------------------------------

#     for n in range(1,nt-1):
#         dimu = np.sum(ukeep[n*dim_x:(n+1)*dim_x])  # find out if i can just remove elements from Ax after assembly
#         Theta = sp.diags(Thetavec[n*dimu:(n+1)*dimu])
        
#         # top blocks
#         op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x]) - D_t.T @ (S[dim+dimut+(n+1)*dim_x:dim+dimut+(n+2)*dim_x])
#         # middle blocks
#         op[dim+n*dimu:dim+(n+1)*dimu] = (Q22 + Theta) @ S[dim+n*dimu:dim+(n+1)*dimu] + J.T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x])
#         # bottom blocks
#         op[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x] = -D_t @ (S[(n-1)*dim_x:n*dim_x]) + Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dimu:dim+(n+1)*dimu])
    
#     # ---------------------------- final timestep --------------------------------------

#     n = nt-1
#     dimu = np.sum(ukeep[n*dim_x:(n+1)*dim_x])
#     Theta = sp.diags(Thetavec[n*dimu:(n+1)*dimu])
    
#     # top blocks
#     op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x])
#     # middle blocks
#     op[dim+n*dimu:dim+(n+1)*dimu] = (.5*Q22 + Theta) @ S[dim+n*dimu:dim+(n+1)*dimu] + J.T @ S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x]
#     # bottom blocks
#     op[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x] = -D_t @ (S[(n-1)*dim_x:n*dim_x]) + Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ S[dim+n*dimu:dim+(n+1)*dimu]
    
#     return op

def _update_SQPt(n,nt,dt,y_,adj_,f_hat_0,y_hat_0,funcspace,y,v,bc,c_NL):

    b = np.zeros(nt*n)
    c = np.zeros(2*nt*n)
    As = []
    Q11s = []
    
    for j in range(nt):
        yt_ = y_[j*n:(j+1)*n]
        adjt = adj_[j*n:(j+1)*n]
        
        # update A
        afunc = Function(funcspace)
        afunc.vector()[:] = d_prime(yt_,c_NL)
        a = dt*(inner(grad(y), grad(v))*dx + afunc*y*v*dx + 1/dt*y*v*dx)
        # D = assemble(a)
        
        # update b
        bfunc = Function(funcspace)
        bfunc.vector()[:] = -d(yt_,c_NL) + d_prime(yt_,c_NL)*yt_
        f_hat = dt*(f_hat_0[j]*v*dx + bfunc*v*dx)
        # bt = assemble(f_hat)
        
        # update Q
        qfunc = Function(funcspace)
        qfunc.vector()[:] = d_dblprime(yt_,c_NL)*adjt
        fq11 = assemble((y*v*dx + qfunc*y*v*dx))
            
        # update c
        cfunc = Function(funcspace)
        cfunc.vector()[:] = d_dblprime(yt_,c_NL)*yt_*adjt
        ct = -assemble((y_hat_0[j]*v*dx + cfunc*v*dx))
        
        # bc.apply(fq11,ct)
        
        # construct
        # bc.apply(D,bt)
        D,bt = assemble_system(a,f_hat,bc)
        # yh = Function(funcspace)
        # solve(D, yh.vector(), bt, "lu")
        # print(j, yh.vector().norm("l2"))


        mat = as_backend_type(D).mat()
        D = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
        
        # D*=dt
        
        # print(D.toarray())
        # print('/n',j)
        # print(np.linalg.norm(spla.spsolve(D,np.random.random(n))))
        # print('smaller cond',np.linalg.cond(D.toarray()))
        # print('eigs small',np.linalg.eigvals(D.toarray()))

        
        As.append(D)
        b[j*n:(j+1)*n] = bt
        
        if j == nt-1:
            fq11 *= .5
            ct *= .5
        q11 = as_backend_type(fq11).mat()
        Q11 = sp.csr_matrix(q11.getValuesCSR()[::-1], shape=q11.size)
        
        Q11*=dt
        
        Q11s.append(Q11)
        c[j*n:(j+1)*n] = ct
        
    

    return As, Q11s, b, c


# newton

def IPM_SQPt(dim_x,nt,dt,f_hat_0,y_hat_0,u_a,u_b,V,y_func,v_func,beta,Mass0,Massbc,Massu0,bc,c_NL,x0=None,
            alphatype='line',tol=1e-6,maxiter=100,solver='exact',itstart=15,fix_tol=1e-8,
            tol_new=0.0,inner_show=False,outer_show=True,tolmax=None,tol0=None,restart=1000,maxinner=1000,vcycl=3):
    n = nt*dim_x*2 #d_fenics.vector().get_local().shape[0]*2
    m = nt*dim_x # n*nt
    print('\n',m,'eq constraints,',n,'variables')
    
    if x0 is None:
        x = np.ones(n)*1e-2
    else:
        x = x0
    # x = xex*.995
    adj = np.zeros(m)
    s = np.ones(n)*1e+3
    z_vec = np.zeros(n)

    # Set fixed parameters, see below.
    sigma1 = 0.5
    sigmamin = 1e-2
    sigmamax = 0.95
    iter = 0
    # alpha_x = 0
    # alpha_s = 0
    rho = .9995
    
    iter_inner = []
    info = 0
    
    if outer_show:
        print('IPM\tpinf\t\tdinf\t\tmu\t\t(Inner)')
        itn = '-'
    
    tim.tik()
    
    cond = True
    
    condi = np.zeros(m,dtype=bool)
    Massu = Massu0
    Mass = Mass0
    
    condilist1 = []
    condilist2 = []
    tolcondis = [.475,.465,.545,.595,.6,.65,.7,.75,.8,.85,.9,.95]
    msmall = m
    condi2 = np.zeros(m,dtype=bool)

    while iter < maxiter:
        iter = iter + 1
        # if outer_show:
            # print('\nIPM iter', iter)
        # tim.tik()
        
        # update matrices and rhs
        y = x[:m]
        u = x[m:]
        z_ua = s[:m]
        z_ub = s[m:]
        z_vec = np.concatenate((np.zeros(m), z_ua - z_ub)) # check use

        Kmats, Q11s, b, c = _update_SQPt(dim_x,nt,dt,y,adj,f_hat_0,y_hat_0,V,y_func,v_func,bc,c_NL)
        
        # notcondi = ~condi
        # mr = notcondi.sum()
        # c = np.concatenate((c[:m], np.zeros(mr)))
        # # remove columns corresponding to condi true
        # Massu = Massu0[:, notcond]
        # Mass = Mass0[:, notcond]
        # zvec = np.concatenate((np.zeros(m), z_ua[notcondi] - z_ub[notcondi]))
        
        
        Q11 = sp.block_diag(Q11s)
        Q22t = dt*beta*Mass
        weights = np.ones(nt)
        # weights[0] *= .5
        weights[-1] *= .5
        Q22 = sp.kron(sp.diags(weights),Q22t)
        Q = sp.block_diag([Q11,Q22])
        
        J = -dt*Massu
        D_t = Massbc
        At = sp.block_diag(Kmats) + sp.kron(sp.diags([1.0],-1,shape=(nt,nt)), -D_t)
        Jl = sp.kron(sp.diags([1.0],shape=(nt,nt)), J)
        A = sp.hstack([At,Jl])
        
        # b*=dt
        c*=dt
        
        if iter == 1:
            xinf0 = np.linalg.norm(A @ x - b)
            sinf0 = np.linalg.norm(A.T @ adj - z_vec + c + Q @ x)
            mu = ((u - u_a).T @ z_ua + (u_b - u).T @ z_ub)/n
            mu = sigma1*mu
            mu0 = mu
            
            if outer_show:
                print(f'0\t{xinf0:8.2e}\t{sinf0:8.2e}\t{mu:8.2e}\t-')

        # Solve the Newton system and calculate residuals
        rhs_bnds = mu*np.concatenate((np.zeros(m), (1/(u - u_a) - 1/(u_b - u))))
        
        # ur = u[notcondi]
        # rhs_bnds = np.concatenate((np.zeros(m), (1/(ur - u_a) - 1/(u_b - ur))))
        # if condi.sum() > 0:
        #     notcondi = ~condi
        #     rhs_bnds[m:][notcondi] *= 0.0
        
        rhs = np.concatenate((-c - A.T @ adj - Q @ x + rhs_bnds, b - A @ x))

        Thetavec = z_ua/(u - u_a) + z_ub/(u_b - u)
        # if condi.sum() > 300:
        #     Thetavec[notcondi] *= 0.0
        Theta = sp.diags(Thetavec)
        
        linop_A = lambda S: Large_LinOpt(S, dim_x,nt,dt,D_t,Kmats,J,Q11s,Q22t,Thetavec)
        curlA = spla.LinearOperator((3*m,3*m), linop_A)
        
        
        # smaller 
        # msmall = (~condi2).sum()
        # xalt = np.concatenate((x[:m], x[m:][~condi2]))
        # ualt = x[m:][~condi2]
        # z_uaalt = s[:m][~condi2]
        # z_ubalt = s[m:][~condi2]
        # z_vecalt = np.concatenate((np.zeros(m), z_uaalt - z_ubalt)) # check use
        # Qalt = sp.block_diag([Q11,sp.csr_matrix(Q22)[~condi2][:,~condi2]])
        # Jlalt = sp.kron(sp.diags([1.0],shape=(nt,nt)), J, format='csr')[:,~condi2]
        # Aalt = sp.hstack([At,Jlalt])
        # calt = np.concatenate((c[:m], c[m:][~condi2]))
        # rhs_bndsalt = mu*np.concatenate((np.zeros(m), (1/(ualt - u_a) - 1/(u_b - ualt))))
        # rhsalt = np.concatenate((-calt - Aalt.T @ adj - Qalt @ xalt + rhs_bndsalt, b - Aalt @ xalt))
        # Thetavecalt = z_uaalt/(ualt - u_a) + z_ubalt/(u_b - ualt)
        # Thetaalt = sp.diags(Thetavecalt)
        # linop_Aalt = lambda S: Large_LinOptalt(S, dim_x,nt,dt,D_t,Kmats,J,Q11s,Q22t,Thetavecalt)
        # curlAalt = spla.LinearOperator((2*m+msmall,2*m+msmall), linop_Aalt)
        
        
        if tolmax and tol0 is not None:
            vartol = max(tolmax,mu/mu0*tol0)
            fix_tol = vartol
            
        if solver == 'ipgmres':
            
            # r_Palt = -(Aalt @ xalt - b)
            # r_Dalt = -(Aalt.T @ adj - z_vecalt + calt + Qalt @ xalt)
            # r_mualt = np.concatenate((mu - z_uaalt*(ualt - u_a),mu - z_ubalt*(u_b - ualt)))
            # theta_invalt = np.concatenate((z_uaalt/(ualt - u_a), z_ubalt/(u_b - ualt)))
            
            r_P = -(A @ x - b)
            r_D = -(A.T @ adj - z_vec + c + Q @ x)
            r_mu = np.concatenate((mu - z_ua*(u - u_a),mu - z_ub*(u_b - u)))
            theta_inv = np.concatenate((z_ua/(u - u_a), z_ub/(u_b - u)))
            
            mls = []
            for k in range(nt):
                ml = pyamg.smoothed_aggregation_solver(Kmats[k])#+Q11s[k])
                mls.append(ml)
            
            Pnew = lambda y: prec_new(y,Q11,Q22+Theta,At,Jl,nt,dim_x,mls,D_t,vcyc=vcycl)
            P = spla.LinearOperator((3*m,3*m), Pnew)
            
            # Pnewalt = lambda y: prec_new(y,Q11,Q22+Theta,At,Jl,nt,dim_x,mls,D_t,vcyc=vcycl)
            # P = spla.LinearOperator((3*m,3*m), Pnew)
            
            lhs, ds, p_inf, d_inf, mu1, alpha_x, alpha_s,itn = ipgmres(curlA,rhs, A,Q,Q11,Q22,At,Jl,Theta,b,theta_inv,r_P,r_D,r_mu,
                x,s,rho,u_a,u_b,c,mu,sigmamin,sigmamax,tol_new,alphatype,M=P, rtol=fix_tol,restart=restart,maxiter=maxinner)
            # print(np.linalg.norm(lhs))
            #print('new tol:', alpha_x)
            #tol_new = alpha_x
            
            dxx = lhs[:n]
            dadj = lhs[n:] # dual step
            
            

            
            ## Mu affine step --------------------------------------------------------------
            tolcondi = tolcondis[len(condilist2)]
            dxbx = dxx[m:]/(u_b - x[m:])
            dxax = dxx[m:]/(x[m:] - u_a)
            condi = dxax < -tolcondi
            condi2 = dxbx > tolcondi
            # # condisum = condi + condi2
            if condi.sum() > 0:
                print('condi',condi.sum())
            #     if len(condilist1) > 0:
            #         for i, old in enumerate(condilist1):
            #             overlap = np.sum(condi & old)
            #             percentage = overlap / np.sum(condi)
            #             print(f'condi overlap with list {i}: {percentage:.2f}')
            #     condilist1.append(condi)
            if condi2.sum() > 0:
                print('condi2',condi2.sum())
            #     if len(condilist2) > 0:
            #         for i, old in enumerate(condilist2):
            #             # print('old',np.where(old)[0])
            #             # print('new',np.where(condi2)[0])
            #             # overlap = np.sum(condi2 & old)
            #             # percentage =  #/ np.sum(condi2)
            #             print('condi2 overlap with prev list:',i, np.sum(condi2 & old))
            #     condilist2.append(condi2)
            
            
            
                # print(Thetavec[condi2])
            # print(Q11.diagonal())
                # msmall = m - condi2.sum()
                
                
            # print('condi',condi.sum(),condi2.sum())
            # print(len(condilist1),len(condilist2))
                # print(x[m:][condi],x[m:][condi2])
            
            # dz_uaaff = -z_ua * dxx[m:]/(u - u_a) - z_ua
            # dz_ubaff = z_ub * dxx[m:]/(u_b - u) - z_ub
            # dsaff = np.concatenate((dz_uaaff, dz_ubaff))
            # alpha_xaff = 1.0
            # alpha_saff = get_alpha(x,s,dxx,dsaff,m,1.0,u_a,u_b,c,Q,0.0,A,b,alphatype=None)[1]
            # condition = ds/s > -.95
            # if condisum > 0:
            #     plt.plot(x[m:])
            #     plt.plot(dxx[m:]/(x[m:] - u_a))
            #     plt.plot(dxx[m:]/(u_b - x[m:]))
            #     # plt.plot(ds/s)
            #     plt.legend(['x','dxx/(x-u_a)','u_b'])#,'ds/s'])
            #     plt.show()
            # xaff = x + alpha_xaff * dxx
            # saff = s + alpha_saff * dsaff
            # saff[condition] = (s + dsaff)[condition] # full step, u is a the bound so s just needs to be non-zero
            
            # uaff = xaff[m:]
            # z_uaaff = saff[:m]
            # z_ubaff = saff[m:]
            # muaff = ((uaff - u_a).T @ z_uaaff + (u_b - uaff).T @ z_ubaff)/n
            
            ## -------------------------------------------------------------
                        
            # Make step
            x = x + alpha_x * dxx
            adj = adj + alpha_s * dadj
            s = s + alpha_s * ds

            # indic = lhs[m:n]/u
            # plt.plot(indic[x[m:n] > u_b-1e-6],marker='o',label='change')
            # plt.plot(x[m:n][x[m:n] > u_b-1e-6],linestyle='--',label='u')
            # plt.legend()
            # plt.show()
            
            # print(iter, mu,
            #         np.min(x[m:] + alpha_bd), np.min(alpha_bd - x[m:]),   # must stay > 0
            #         np.min(s[:m]), np.min(s[m:]),                      # must stay > 0
            #         alpha_x, alpha_s)
            # nV   = V.dim()
            # xc   = x[m:]
            # print("len(x[m:]) =", len(xc), " expected:", Nt*nV)   # must match exactly
            # idx      = np.argmin(alpha_bd - x[m:])
            # k, dof   = divmod(idx, dim_x)
            # bdofs    = set(DirichletBC(V, Constant(0.0), 'on_boundary').get_boundary_values().keys())
            # print("time step:", k, " dof:", dof, " boundary dof:", dof in bdofs,
            #     " value:", x[m:][idx], " coords:", V.tabulate_dof_coordinates()[dof])
            
            # viol = np.max(x[m:] - alpha_bd)
            # print("max violation:", viol, " relative:", viol/alpha_bd)
            # print("min x:", np.min(x[m:]), " max x:", np.max(x[m:]))
            # print(-1/min(np.append(-np.divide(dxx[m:], u - u_a) + 1e-15,-1))*rho,alpha_x)
            
            xinf = p_inf
            sinf = d_inf
            mu = mu1
            
        else:
            if solver == 'gmres':
                iters = []
                def counter(residual):
                    iters.append(residual)
                    # print('count',residual)
                
                mls = []
                for k in range(nt):
                    ml = pyamg.smoothed_aggregation_solver(Kmats[k])#+Q11s[k])
                    mls.append(ml)
                Pnew = lambda y: prec_new(y,Q11,Q22+Theta,At,Jl,nt,dim_x,mls,D_t,vcyc=vcycl)
                P = spla.LinearOperator((3*m,3*m), Pnew)
                                    
                # D_bnds = sp.block_diag((sp.csc_matrix((m,m)),Theta))
                # exactA = sp.csc_matrix(sp.bmat([ [Q + D_bnds, A.T], [A, None] ]))
                # np.random.seed(0)
                # xx = np.random.rand(3*m)
                # print('hrer',np.linalg.norm((P @ xx - spla.spsolve(exactA,xx))))
                
                lhs,info = spla.gmres(curlA,rhs,rtol=fix_tol, restart=restart, maxiter=maxinner, M=P,callback_type='legacy', callback=counter)
                if info != 0:
                    print('Diverged! gmres info',info)
                    break
                # lhs, info = spla.bicgstab(curlA,rhs, callback=counter,rtol=fix_tol,M=P,maxiter=500)
                # print(np.linalg.norm(lhs))
                itn = len(iters)
            else:
                Theta = sp.diags(Thetavec)
                D_bnds = sp.block_diag((sp.csc_matrix((m,m)),Theta))
                
                curlA = sp.csc_matrix(sp.bmat([ [Q + D_bnds, A.T], [A, None] ]))
                lhs = spla.spsolve(curlA, rhs)
                itn = info
                
            dxx = lhs[:n]
            dadj = lhs[n:] # dual step
            dz_ua = (-z_ua * dxx[m:] + mu)/(u - u_a) - z_ua
            dz_ub = (z_ub * dxx[m:] + mu)/(u_b - u) - z_ub
            ds = np.concatenate((dz_ua, dz_ub))
            
            alpha_x,alpha_s = get_alpha(x,s,dxx,ds,m,rho,u_a,u_b,c,Q,mu,A,b,alphatype=alphatype)
            
            ## Mu affine step --------------------------------------------------------------
            
            # condi = dxx[m:]/(u_b-x[m:]) > .5
            # condi = (dxx[m:]/(x[m:] - u_a) < -.5)
            # condi2 = (dxx[m:]/(u_b-x[m:]) > .5)
            # condisum = condi.sum() + condi2.sum()
            # print('condi',condisum)
            
            # dz_uaaff = -z_ua * dxx[m:]/(u - u_a) - z_ua
            # dz_ubaff = z_ub * dxx[m:]/(u_b - u) - z_ub
            # dsaff = np.concatenate((dz_uaaff, dz_ubaff))
            # alpha_xaff = 1.0
            # alpha_saff = get_alpha(x,s,dxx,dsaff,m,1.0,u_a,u_b,c,Q,0.0,A,b,alphatype=None)[1]
            # condition = ds/s > -.95
            # if condisum > 0:
            #     plt.plot(x[m:])
            #     plt.plot(dxx[m:]/(x[m:] - u_a))
            #     plt.plot(dxx[m:]/(u_b - x[m:]))
            #     # plt.plot(ds/s)
            #     plt.legend(['x','dxx/(x-u_a)','u_b','ds/s'])
            #     plt.show()
            # xaff = x + alpha_xaff * dxx
            # saff = s + alpha_saff * dsaff
            # saff[condition] = (s + dsaff)[condition] # full step, u is a the bound so s just needs to be non-zero
            
            # uaff = xaff[m:]
            # z_uaaff = saff[:m]
            # z_ubaff = saff[m:]
            # muaff = ((uaff - u_a).T @ z_uaaff + (u_b - uaff).T @ z_ubaff)/n
            
            ## -------------------------------------------------------------
            
            x = x + alpha_x * dxx            
            adj = adj + alpha_s * dadj
            s = s + alpha_s * ds
            
            u = x[m:]
            z_ua = s[:m]
            z_ub = s[m:]
            z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))
            
            xinfvec = A @ x - b
            sinfvec = A.T @ adj - z_vec + c + Q @ x
            mu = ((u - u_a).T @ z_ua + (u_b - u).T @ z_ub)/n
            # print(mu)
            # if condi.sum() > 0:
            #     notcondi = ~condi
            #     xinfvec[condi] *= 0.0
            #     sinfvec[m:][condi] *= 0.0
            #     mu = (u_b - u[notcondi]).T @ z_ub[notcondi]/notcondi.sum()
            xinf = np.linalg.norm(xinfvec)
            sinf = np.linalg.norm(sinfvec)
            # muold = mu.copy()
            
            # print('mu',mu)
            # if np.sum(condii) > 0:
            #     plt.plot(A@x-b, label='primal res')
            #     plt.legend()
            #     plt.show()
            
            # itn = info
        iter_inner.append(itn)
        
        print("min u:", np.min(x[m:]), " max u:", np.max(x[m:]))
        

        # Print the values
        if outer_show:
            print(f'{iter}\t{xinf:8.2e}\t{sinf:8.2e}\t{mu:8.2e}\t{itn}')
        
        
        # Check for termination. We have found a sufficiently accurate
        # solution if the relative primal residual, the relative dual
        # residual and the duality measure are all below tol.
        test1 = xinf #/xinf0
        test2 = sinf #/sinf0
        
        if (test1 < tol) and (test2 < tol) and (abs(mu) < tol) and (iter > 6):
            print('optimal solution found')
            break
        elif not test1 < 1e+10 or not test2 < 1e+10:
            print('ipm diverged in iteration', iter)
            break
        else:
            # Choose the centering parameter sigma. In the first iteration we
            # use the default value sigma1. In all later iterations we choose
            # sigma depending on the step lengths in the previous iteration.
            # sigma is the reduction in mu
            
            sigma = max(1 - alpha_x, 1 - alpha_s)#**3
            
            # print('sigma', sigma)
            # sigma = (muaff/mu)**3
            # sigmaold = sigma
            # print('sigma',max(1 - alpha_x, 1 - alpha_s)**3,(muaff/mu)**3)
            # print(mu,muaff, mu*sigmaaff)
            sigma = min(sigma, sigmamax)
            sigma = max(sigma, sigmamin)
            
            # if iter < 5:
            #     sigma = 0.001
            
            mu = sigma * mu
            # print('mu target', mu)
            # if (test1 < 10000*tol) and (test2 < 10000*tol) and (abs(mu) < 10000*tol):
            #     cond = False
    # np.save('res.npy',A@x-b)
    tim.tok()
    # Print the values
    print(f'ipm iterations: {iter:4d}')
    print(f'primal feasibility: {xinf:8.2e}')
    print(f'dual feasibility: {sinf:8.2e}')
    print(f'complementarity: {mu:8.2e}')
    
    
    for old in condilist2:
        print('condi2 overlap with true bd',np.sum(old),np.sum(old & (x[m:] > u_b*.99)),np.sum(x[m:] > u_b*.99))
    # print(len(condilist1),len(condilist2))
    # if solver=='ipminres':
    # print(f'avg, last, total inner iter: {int(np.round(np.mean(iter_inner),0))}, {iter_inner[-1]}, {np.sum(iter_inner)}')

    return x, adj, s, xinf, sinf, mu, iter, iter_inner


set_log_level(40)
beta = float(sys.argv[3])
c_NL = 1.0
T = 2.0
alpha_bd = .3 #(np.exp(T)-1)*.5
u_a = -alpha_bd
u_b = alpha_bd
Mvec = np.array([int(sys.argv[1])])
errors = []
ts1 = T/2
# ts2 = .75
# L = 1.0
# s = 1.0
x1 = 0.0
x2 = 8.0

# c_NL     = 1.0          # d(y) = -y + (1/c_NL) y^3
# nu       = 1.0          # diffusion constant
# T        = 1.0          # final time
# beta     = 1e-2         # 1/beta multiplies the tracking term
# alpha_bd = 0.5          # control bound: -alpha_bd <= c <= alpha_bd

# L        = 4.0          # domain Omega = (-L, L)^2
# R0       = 1.5          # bubble radius
# xs       = 2.0         # initial bubble centre (x-coordinate)
# v        = 0.5          # bubble speed in x-direction

# a_bl = 1.6    # start of boundary strip (must exceed max |front position| = 2.5)

# def xi(s):
#     """Smoothed coordinate: equals s for |s|<=a, zero slope at |s|=Lx."""
#     return (f"(fabs({s}) <= a ? ({s}) : "
#             f"(({s}) > 0 ? 1.0 : -1.0)*(fabs({s}) - pow(fabs({s}) - a, 3)/(3.0*pow(Lx - a, 2))))")

# r_y0    = f"sqrt(pow({xi('x[0]')} - xs, 2) + pow({xi('x[1]')}, 2))"
# r_ystar = f"sqrt(pow({xi('x[0]')} - (xs + v*t), 2) + pow({xi('x[1]')}, 2))"



for M in Mvec:
    dim_x = M**2
    Nt = 8*M
    Dt = T/Nt

    print('\nsystem size:', 3*Nt*dim_x,'space 1D:',M,'timesteps:',Nt,sys.argv[1:])

    # Create mesh and define function space
    mesh = RectangleMesh(Point(x1,x1),Point(x2,x2),M-1,M-1)
    # mesh = RectangleMesh(Point(0,0),Point(20,20),M-1,M-1)
    # mesh = UnitSquareMesh(M-1,M-1)
    V = FunctionSpace(mesh, 'P', 1)
    y_soln_func = Function(V)
    coordinates = mesh.coordinates()
    v2d = vertex_to_dof_map(V)
    d2v = dof_to_vertex_map(V)

    # Define variational problem
    y_func = TrialFunction(V)
    v_func = TestFunction(V)
    # bc = DirichletBC(V, -1.0, DomainBoundary())
    bc = []
    dummy = inner(Constant(0.0),v_func)*dx

    # assemble mass matrix
    fmat = assemble(y_func*v_func*dx)#+inner(grad(y_func), grad(v_func))*dx)
    mat = as_backend_type(fmat).mat()
    Mmass = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    
    # mat = as_backend_type(assemble_system(Dt*y_func*v_func*dx,dummy,bc)[0]).mat()
    # Mmass = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    matbc = as_backend_type(assemble_system(y_func*v_func*dx,dummy,bc)[0]).mat()
    Massbc = sp.csr_matrix(matbc.getValuesCSR()[::-1], shape=mat.size)
    # print('mass diff',spla.norm(Mmass-Massbc))
    Massu = Massbc.copy()
    # boundary_dofs = list(DirichletBC(V, 0.0, DomainBoundary()).get_boundary_values().keys())
    # Massu.setdiag(np.where(np.isin(np.arange(Massu.shape[0]), boundary_dofs), 0.0, Massu.diagonal()))
    # Massu.eliminate_zeros()
    
    # exact soln
    V_elt = V.ufl_element()
    bs = []
    cs = []
    c1s = []
    gradcs = []
    yexs = []
    gradcs = []

    tvec = np.linspace(0,T,Nt+1)
    # n1 = int(np.sum(tvec[1:] < ts1))      # number of forward steps
    # n_hold = Nt - 2*n1              # constant steps between forward and reverse
    # print(n1,n_hold,Nt)
    # assert n_hold >= 0, "ts1 is too late: not enough steps left to reverse fully"
    # y0 = Expression('x[0] > 9 && x[0] < 11 && x[1] > 9 && x[1] < 11 ? 1.2*sqrt(3) : 0', element=V_elt)
    # y0 = Expression('.1*b*(tanh(x[0]-9) - tanh(x[0]-11))*(tanh(x[1]-9) - tanh(x[1]-11))',b=float(np.sqrt(1/c_NL)), eps=1.0, element=V_elt)
    # y0 = Expression('.1*sqrt(3)*exp(-(pow(x[0]-10, 2) + pow(x[1]-10, 2))/8)', element=V_elt)
    # y0 = Expression('sqrt(3)/(1 + exp(sqrt(pow(x[0], 2) + pow(x[1], 2)) - 4))', element=V_elt)
    # y0 = Expression('sqrt(3)/(1 + exp(sqrt(pow(x[0]-5, 2) + pow(x[1]-5, 2)) - 1.5))', element=V_elt)
    # y0 = Expression('sqrt(3)*exp(-(pow(x[0]-5, 2) + pow(x[1]-5, 2))/2)', element=V_elt)
    # y0 = Expression('.1*sqrt(3)*exp(-10*(pow(x[0]-0, 2) + pow(x[1]-0, 2)))', element=V_elt)
    # y0 = Expression(
    #     'A*exp(-((x[0]-xc)*(x[0]-xc) + (x[1]-yc)*(x[1]-yc))'
    #     '/(2.0*sigma*sigma))'
    #     '*(1.0-x[0]*x[0])*(1.0-x[1]*x[1])',
    #     element=V_elt,
    #     A=0.08,
    #     xc=0.0,
    #     yc=0.0,
    #     sigma=0.4
    # )
    # y0 = Expression('.5*(1+tanh(x[0])*tanh(x[1]))', element=V_elt)
    # p = plot(interpolate(y0,V))
    # plt.colorbar(p)
    # plt.show()
    # y0 = Expression('x[0] > -0.1 && x[0] < 0.1 && x[1] > -0.1 && x[1] < 0.1 ? 1.2*sqrt(3) : 0', element=V_elt)
    # y0 = Expression('.5*cos(pi/(2*L)*x[0])*cos(pi/(2*L)*x[1])', element=V_elt,T=float(T),t=float(tvec[0]),L=L) #  works for L=3,s=1.0, alphabd=.3 or smaller (better active), and neumann bcs
    # y0 = Expression('.5*cos(pi/2*x[0])*cos(pi/2*x[1])', element=V_elt,T=float(T),t=float(tvec[0]))
    # y0 = Expression('sqrt(c_NL)*tanh((R0 - sqrt(pow(x[0] - xs, 2) + pow(x[1], 2)))/sqrt(2.0))',
    #             element=V_elt, T=float(T), t=float(tvec[0]),
    #             c_NL=float(c_NL), R0=float(R0), xs=float(xs))
    # y0 = Expression(f"sqrt(c_NL)*tanh((R0 - {r_y0})/sqrt(2.0))",
    #             element=V_elt, T=float(T), t=float(tvec[0]),
    #             c_NL=float(c_NL), R0=float(R0), xs=float(xs),
    #             a=float(a_bl), Lx=float(L))
    y0 = Expression("sqrt(c_NL)*0.5*(1 + tanh((R0 - sqrt(pow(x[0]-Lb/2,2) + pow(x[1]-Lb/2,2)))/w))"
        "*tanh(x[0]/d)*tanh((Lb-x[0])/d)*tanh(x[1]/d)*tanh((Lb-x[1])/d)",
        c_NL=c_NL, R0=.5, Lb=8.0, w=0.5, d=0.1, element=V_elt)

    
    # p=plot(interpolate(y0,V))
    # plt.colorbar(p)
    # plt.show()
    yhatold = y0
    ynats = []
    ynat = Function(V)
    # y_hat = Function(V)
    
    ipmvec = np.empty((2, Nt, dim_x))
    
    neglap = as_backend_type(assemble_system(inner(grad(y_func), grad(v_func))*dx,dummy,bc)[0]).mat()
    neglap = sp.csr_matrix(neglap.getValuesCSR()[::-1], shape=mat.size)

    for j in range(1,Nt+1):
        fhat = Constant(0.0)
        # fhat = 
        ynat = Function(V)
        if tvec[j] < ts1:
            solve(Dt*inner(grad(y_func), grad(v_func))*dx + y_func*v_func*dx == Dt*(-d(yhatold,c_NL)+fhat)*v_func*dx + yhatold*v_func*dx,ynat,bc)
        else:
            solve(Dt*.0001*inner(grad(y_func), grad(v_func))*dx + y_func*v_func*dx == Dt*(-d(yhatold,c_NL)+fhat)*v_func*dx + yhatold*v_func*dx,ynat,bc)
        # else:
        #     # ynat = Expression('(2/(pi*pi)*exp(T)-2/(2+pi*pi)*exp(t))*(4/pi)*sin(pi*x[0])*sin(pi*x[0])*cos(pi/2*x[1])',
        #         # element=V_elt, T=float(T), t=float(tvec[0]))
        #     # ynat = Expression('(2/(pi*pi)*exp(T)-2/(2+pi*pi)*exp(t))*(32/(pi*pi*pi))*((x[0]*x[0]+x[1]*x[1] < 1.0) ? pow(sin(pi*sqrt(x[0]*x[0]+x[1]*x[1])),2) : 0.0)',
        #         # element=V_elt, T=float(T), t=float(tvec[0]))
        #     ynat = y0
            # plot(interpolate(ynat,V))
            # plt.show()
            
        yhatold = ynat
        
        if j == 1:
            fhat += 1/Dt*y0
        
        bs.append(fhat)
        # ynats.append(ynat.copy())
        
        y_hat = interpolate(ynat,V)
        # y_hat  = Expression('.5*(1 - s*(1 - cos(pi*t/T)))*cos(pi/(2*L)*x[0])*cos(pi/(2*L)*x[1])',
        #             element=V_elt, s=float(s), T=float(T), t=float(tvec[j]), L=L)
        # y_hat = Expression('sqrt(c_NL)*tanh((R0 - sqrt(pow(x[0] - (xs + v*t), 2) + pow(x[1], 2)))/sqrt(2.0))',
        #             element=V_elt, T=float(T), t=float(tvec[j]),
        #             c_NL=float(c_NL), R0=float(R0), xs=float(xs), v=float(v))
        # y_hat = Expression(f"sqrt(c_NL)*tanh((R0 - {r_ystar})/sqrt(2.0))",
        #         element=V_elt, T=float(T), t=float(tvec[j]),
        #         c_NL=float(c_NL), R0=float(R0), xs=float(xs), v=float(v),
        #         a=float(a_bl), Lx=float(L))
        if j in [1, Nt//2, Nt]:
            p=plot(ynat,mesh=mesh)
            plt.colorbar(p)
            plt.show()
        cs.append(y_hat)
        ipmvec[0,j-1] = interpolate(y_hat,V).vector().get_local()
        if j > 1:
            ipmvec[1,j-1] = 1/Dt*Mmass@(ipmvec[0,j-1] - ipmvec[0,j-2]) + Mmass@d(ipmvec[0,j-1], c_NL) + neglap @ ipmvec[0,j-1]
        
    
    # ymid = ynats[0]#Nt//2]
    # for j in range(Nt):
    #     y_hat = Function(V)
    #     k = 10.0
    #     t0 = ts1
    #     t = tvec[j]
    #     s0 = 1 / (1 + np.exp(-k*(0-t0)))
    #     s1 = 1 / (1 + np.exp(-k*(tvec[-1]-t0)))
    #     w = (1 / (1 + np.exp(-k*(t-t0))) - s0) / (s1 - s0)
    #     y_hat.assign(w*ymid + (1 - w)*ynats[j]) #
    #     # y_hat = ynats[j]
    #     ipmvec[0,j] = y_hat.vector().get_local()
        
    #     # yexs.append(ynat)
    #     cs.append(y_hat)
        
        
    #     # ipmvec[0,j-1] = ynat.vector().get_local()
    #     if j > 0:
    #         ipmvec[1,j] = 1/Dt*Mmass@(ipmvec[0,j] - ipmvec[0,j-1]) + Mmass@d(ipmvec[0,j], c_NL) + neglap @ ipmvec[0,j]
    # ytime_ipm = ipmvec[0].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
    # U = ytime_ipm[:, :, M//2]    # shape: (Nt, M)

    # fig, ax = plt.subplots(figsize=(7, 4.5))

    # im = ax.imshow(
    #     U,
    #     extent=[x1, x2, 0, T],
    #     origin="lower",
    #     aspect="auto",
    #     cmap="viridis"
    # )

    # ax.set_xlabel(r"$x_1$", fontsize = 18)
    # ax.set_ylabel(r"$t$", fontsize = 18)
    # # plt.xticks([-1,-.5,0,.5,1],fontsize = 16)
    # plt.yticks(fontsize = 16)

    # cbar = fig.colorbar(im, ax=ax)
    # # cbar.set_label(r"$f(x,y_0,t)$")
    # cbar.ax.tick_params(labelsize=16)

    # plt.tight_layout()
    # # plt.savefig(f'soly{M}.eps')
    # plt.show()
    
    # ytime_ipm = ipmvec[1].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
    # U = ytime_ipm[:, :, M//2]    # shape: (Nt, M)

    # fig, ax = plt.subplots(figsize=(7, 4.5))

    # im = ax.imshow(
    #     U,
    #     extent=[x1, x2, 0, T],
    #     origin="lower",
    #     aspect="auto",
    #     cmap="viridis"
    # )

    # ax.set_xlabel(r"$x_1$", fontsize = 18)
    # ax.set_ylabel(r"$t$", fontsize = 18)
    # # plt.xticks([-1,-.5,0,.5,1],fontsize = 16)
    # plt.yticks(fontsize = 16)

    # cbar = fig.colorbar(im, ax=ax)
    # # cbar.set_label(r"$f(x,y_0,t)$")
    # cbar.ax.tick_params(labelsize=16)

    # plt.tight_layout()
    # plt.savefig(f'soly{M}.eps')
    # plt.show()
    # ipmvec[1] = np.clip(ipmvec[1],u_a*.9, u_b*.9) ## for negative u_a
    ipmvec[1] = np.ones((Nt,dim_x))*1e-2
    xguess = ipmvec.flatten()
    # break

    x,adj,s,pinf,dinf,mu,ipm_iters,iter_inner = IPM_SQPt(dim_x,Nt,Dt,bs,cs,u_a,u_b,V,y_func,v_func,beta,Mmass,Massbc,Massu,bc,c_NL,x0=None,solver=sys.argv[2],tol_new=.9,
                                                         alphatype=None,tol=1e-5,restart=30,fix_tol=1e-6,maxiter=50,maxinner=2000,vcycl=3)
    # print(np.max(x[Nt*dim_x:]),np.min(x[Nt*dim_x:]
    print('total inner its:',sum(iter_inner))
    print('avg inner its:',np.mean(iter_inner))
    print('norm of solution',np.linalg.norm(x))
    # xltol = np.load('u.npy')
    # print('solution error',np.linalg.norm(x[:Nt*dim_x]-xltol[:Nt*dim_x])/np.linalg.norm(xltol[:Nt*dim_x]))
    np.save('figures/distx.npy',x)
    np.save('figures/distadj.npy',adj)

    # np.save('solxbd25.npy',x)
    # np.save('soladjbd64.npy',adj)
    
Nt_ = Nt
U = np.zeros((Nt_, M, M)); P = np.zeros((Nt_, M, M))
C = np.zeros((Nt_, M, M))
for k in range(Nt_):
    blk  = x[k*dim_x:(k+1)*dim_x]
    ablk = adj[k*dim_x:(k+1)*dim_x]
    U[k] = blk[v2d].reshape(M, M)
    P[k] = ablk[v2d].reshape(M, M)
    # c_k = np.zeros(2*dim_x)                                   # mixed-space vector
    # c_k[boundary_dofs] = x[2*dim_x*Nt_ + dimu*k : 2*dim_x*Nt_ + dimu*(k+1)]
    C[k] = x[dim_x*Nt+k*dim_x:dim_x*Nt+(k+1)*dim_x][v2d].reshape(M, M)                     # same extraction as the states

X = coordinates[:, 0].reshape(M, M); Y = coordinates[:, 1].reshape(M, M)
# Ustar = 0.4*np.cosh(kappa*(X-0.5))*np.sin(np.pi*Y)
# kappa = float(np.sqrt(np.pi**2 + 1))                        # ≈ 3.3037
# Ustar_t = lambda t: 0.8*np.cosh(kappa*(X-0.5))*np.exp(-((Y-(0.5+0.25*np.sin(2*np.pi*t/T)))/0.2)**2)*np.sin(np.pi*Y)
# ns = dict(x=[X, Y], pow=np.power, exp=np.exp, sin=np.sin, cos=np.cos, sqrt=np.sqrt,
#           tanh=np.tanh, cosh=np.cosh, pi=np.pi, element=V_elt, T=float(T),
#                           c_NL=float(c_NL), R0=float(R0), xs=float(xs), v=float(v),
#                           a=float(a_bl), Lx=float(L))
# expr = "0.8*(pow(1-x[0],2)*exp((beta+2)*x[0])*exp(-pow((x[1]-(0.5+0.25*sin(2*pi*t/T)))/0.2,2))*sin(pi*x[1])+pow(x[0],2)*exp((-beta-2)*(x[0]-1))*exp(-pow((x[1]-(0.5-0.25*sin(2*pi*t/T)))/0.2,2))*sin(pi*x[1]))"
# expr = f"sqrt(c_NL)*tanh((R0 - {r_ystar})/sqrt(2.0))"
# = Expression(f"sqrt(c_NL)*tanh((R0 - {r_ystar})/sqrt(2.0))",
#                 element=V_elt, T=float(T), t=float(tvec[j]),
#                 c_NL=float(c_NL), R0=float(R0), xs=float(xs), v=float(v),
#                 a=float(a_bl), Lx=float(L))
# Ustar_t = lambda t: eval(expr, {**ns, "t": t})


# def side(mask, coord):
#     o = np.argsort(coord[mask])
#     return C[:, mask][:, o], coord[mask][o]

# C_left,   s_left   = side(np.isclose(X, 0.0), Y)
# C_right,  s_right  = side(np.isclose(X, 1.0), Y)
# C_bottom, s_bottom = side(np.isclose(Y, 0.0), X)
# C_top,    s_top    = side(np.isclose(Y, 1.0), X)


times = [0, Nt_//3,Nt_//2, 2*Nt_//3, Nt_-1]
umin = min(U[i].min() for i in times)
umax = max(U[i].max() for i in times)
cmin = min(C[i].min() for i in times)
cmax = max(C[i].max() for i in times)
print(cmin,cmax)
# e = max(np.abs(U[i]-Ustar).max() for i in times)
# er = []
# for i in times:
#     Ustar_t = Expression(f"sqrt(c_NL)*tanh((R0 - {r_ystar})/sqrt(2.0))",
#                 element=V_elt, T=float(T), t=float(tvec[i]),
#                 c_NL=float(c_NL), R0=float(R0), xs=float(xs), v=float(v),
#                 a=float(a_bl), Lx=float(L))
#     er.append(np.abs(U[i]-Ustar_t).max())
# e = er.max()
# e = max(np.abs(U[i]-Ustar_t(tvec[i])).max() for i in times)
fig, axs = plt.subplots(2, len(times), figsize=(15, 6), constrained_layout=True)
for j, i in enumerate(times):
    im0 = axs[0, j].pcolormesh(X, Y, U[i], cmap='viridis', vmin=umin, vmax=umax, shading='gouraud')
    im1 = axs[1, j].pcolormesh(X, Y, C[i], cmap='viridis', vmin=cmin, vmax=cmax, shading='gouraud')
    # im1 = axs[1, j].pcolormesh(X, Y, V[i], cmap='viridis', vmin=vmin, vmax=vmax, shading='gouraud')
    # im2 = axs[2, j].pcolormesh(X, Y, U[i]-Ustar, cmap='RdBu_r', vmin=-e, vmax=e, shading='gouraud')
    # Ustar_t = Expression(f"sqrt(c_NL)*tanh((R0 - {r_ystar})/sqrt(2.0))",
    #             element=V_elt, T=float(T), t=float(tvec[i]),
    #             c_NL=float(c_NL), R0=float(R0), xs=float(xs), v=float(v),
    #             a=float(a_bl), Lx=float(L))
    # im2 = axs[2, j].pcolormesh(X, Y, U[i]-Ustar_t, cmap='RdBu_r', vmin=-e, vmax=e, shading='gouraud')
    axs[0, j].set_title(f't = {tvec[i+1]:.2f}')
fig.colorbar(im0, ax=axs[0, :], label='y'); fig.colorbar(im1, ax=axs[1, :], label='c')#; fig.colorbar(im2, ax=axs[2, :], label='u - u*')
plt.show()

# fig2, ax2 = plt.subplots(2, 2, figsize=(10, 8), sharey=True, constrained_layout=True)
# for a, Cs, s, name in zip(ax2.flatten(), [C_left, C_right, C_bottom, C_top], [s_left, s_right, s_bottom, s_top], ['x = 0', 'x = 1', 'y = 0', 'y = 1']):
#     m = a.pcolormesh(tvec[1:], s, Cs.T, cmap='viridis', shading='gouraud'); a.set_title(f'c on {name}'); a.set_xlabel('t')
# ax2.flatten()[0].set_ylabel('s'); fig2.colorbar(m, ax=ax2, label='c')
# plt.show()
    
    # ytime_ipm = x[:dim_x*Nt].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
    # U = ytime_ipm[:, :, M//2]    # shape: (Nt, M)

    # fig, ax = plt.subplots(figsize=(7, 4.5))

    # im = ax.imshow(
    #     U,
    #     extent=[x1, x2, 0, T],
    #     origin="lower",
    #     aspect="auto",
    #     cmap="viridis"
    # )

    # ax.set_xlabel(r"$x_1$", fontsize = 18)
    # ax.set_ylabel(r"$t$", fontsize = 18)
    # # plt.xticks([-1,-.5,0,.5,1],fontsize = 16)
    # plt.yticks(fontsize = 16)

    # cbar = fig.colorbar(im, ax=ax)
    # # cbar.set_label(r"$f(x,y_0,t)$")
    # cbar.ax.tick_params(labelsize=16)

    # plt.tight_layout()
    # # plt.savefig(f'soly{M}.eps')
    # plt.show()
    
    # ytime_ipm = x[dim_x*Nt:].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
    # U = ytime_ipm[:, :, M//2]    # shape: (Nt, M)

    # fig, ax = plt.subplots(figsize=(7, 4.5))

    # im = ax.imshow(
    #     U,
    #     extent=[x1, x2, 0, T],
    #     origin="lower",
    #     aspect="auto",
    #     cmap="viridis"
    # )

    # ax.set_xlabel(r"$x_1$", fontsize = 18)
    # ax.set_ylabel(r"$t$", fontsize = 18)
    # # plt.xticks([-1,-.5,0,.5,1],fontsize = 16)
    # plt.yticks(fontsize = 16)

    # cbar = fig.colorbar(im, ax=ax)
    # # cbar.set_label(r"$f(x,y_0,t)$")
    # cbar.ax.tick_params(labelsize=16)

    # plt.tight_layout()
    # # plt.savefig(f'solu{M}.eps')
    # plt.show()
    
    
    # e_fenics = np.zeros(Nt)
    # for k in range(Nt-1):
    # # compute L2 norm of global errorh
    # # using fenics errornorm
    #     y_exact_func = yexs[k]
    #     y_soln_func.vector()[:] = x[dim_x*k:dim_x*(k+1)]
    #     e_fenics[k] = errornorm(y_exact_func, y_soln_func)

    # max_norm2 = np.max(e_fenics)
    # print('Fenics |e|_2 =' , max_norm2)
    # errors.append(max_norm2)
    
# fig, ax = plt.subplots(figsize = (8, 5))
# dx_vec = 1/Mvec
# ax.plot(dx_vec, errors, label = r'$||e||_2$') # fenics 2-norm
# # ax.plot(dx_vec, e, label = r'$||e||_2 $') # 2-norm
# ax.plot(dx_vec, dx_vec**2, linestyle = '--', label = r'$\Delta x^2$') # 2e-8

# ax.set_xscale('log')
# ax.set_yscale('log')
# ax.set_xlabel(r'$\Delta x$', fontsize = 18)
# ax.set_ylabel('error norm', fontsize = 18)
# plt.xticks(fontsize = 16)
# plt.yticks(fontsize = 16)
# ax.legend(loc = 'lower right', fontsize = 12)

# plt.tight_layout()
# # plt.savefig('ipm_errnorm.eps')

# plt.show()



# from matplotlib.animation import FuncAnimation

# # reshape solution to (Nt, M, M)
# # utime_ipopt = x_opt[dim_x*Nt:].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
# utime_ipm = x[:dim_x*Nt].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))

# # adjtime_ipopt = info['mult_g'].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
# # 

# # adjtime_ipoptfd = info['mult_g'].reshape((Nt, dim_x)).reshape((Nt, M, M))

# # grid
# xx_vec = coordinates[:,0]
# yy_vec = coordinates[:,1]
# # x = np.linspace(-L, 3*L, M)
# # y = np.linspace(-L, 3*L, M)
# # X_grid, Y_grid = np.meshgrid(xx, yy)
# xx = xx_vec.reshape(M,M)
# yy = yy_vec.reshape(M,M)

# # y_exact_mat = (2/(np.pi**2)*np.exp(T) - 2/(np.pi**2 + 2)*np.exp(t3d)) * np.cos(np.pi/2 * X3d) * np.cos(np.pi/2 * Y3d)
# tvec = np.linspace(0, T, Nt+1)  # shape (Nt+1,)
# t = tvec[1:]  
# t3d = t[:, None, None]   # shape (Nt, 1, 1)
# X3d = xx[None, :, :]      # shape (1, M, M)
# Y3d = yy[None, :, :]      # shape (1, M, M)
# # utime_exact = np.clip((np.exp(T) - np.exp(t3d)) * np.cos(np.pi/2 * X3d) * np.cos(np.pi/2 * Y3d),-alpha_bd, alpha_bd)
# # adjtime_exact = beta*(np.exp(T)-np.exp(t3d))*np.cos(np.pi/2*X3d)*np.cos(np.pi/2*Y3d)

# # np.save('u9exact.npy',utime_exact)
# soln_time = utime_ipm


# # create figure
# fig = plt.figure(figsize=(8,6))
# ax = fig.add_subplot(111, projection='3d')

# # plot initial surface
# surf = ax.plot_surface(xx, yy, soln_time[0], cmap='viridis')

# def update(frame):
#     ax.clear()
#     ax.plot_surface(xx, yy, soln_time[frame], cmap='viridis')
#     ax.set_zlim(np.min(soln_time), np.max(soln_time))
#     ax.set_title(f'Time step {frame+1}/{Nt}')
#     ax.set_xlabel('x')
#     ax.set_ylabel('y')
#     ax.set_zlabel('solution')
#     return []

# # store FuncAnimation to avoid garbage collection
# ani = FuncAnimation(fig, update, frames=Nt, interval=100)
# ani.save("soly.gif", writer='pillow', fps=10)


# soln_time = x[dim_x*Nt:].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
# # create figure
# fig = plt.figure(figsize=(8,6))
# ax = fig.add_subplot(111, projection='3d')

# # plot initial surface
# surf = ax.plot_surface(xx, yy, soln_time[0], cmap='viridis')

# # store FuncAnimation to avoid garbage collection
# ani = FuncAnimation(fig, update, frames=Nt, interval=100)
# ani.save("solu.gif", writer='pillow', fps=10)


# adjtime_ipm = adj.reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
# soln_time = adjtime_ipm
# # create figure
# fig = plt.figure(figsize=(8,6))
# ax = fig.add_subplot(111, projection='3d')

# # plot initial surface
# surf = ax.plot_surface(xx, yy, soln_time[0], cmap='viridis')

# # store FuncAnimation to avoid garbage collection
# ani = FuncAnimation(fig, update, frames=Nt, interval=100)

# ani.save("soladj.gif", writer='pillow', fps=10)


# xx_vec = coordinates[:,0]
# yy_vec = coordinates[:,1]
# xx = xx_vec.reshape(M,M)
# yy = yy_vec.reshape(M,M)
# v2d = vertex_to_dof_map(V)

# k = 10

# y_ipm = x[k*dim_x:(k+1)*dim_x][v2d]
# u_ipm = x[Nt*dim_x+k*dim_x:Nt*dim_x+(k+1)*dim_x][v2d]
# adj_ipm = adj[k*dim_x:(k+1)*dim_x][v2d]

# YY = y_ipm.reshape(M,M)
# UU = u_ipm.reshape(M,M)
# PP = adj_ipm.reshape(M,M)

# y_exact = (2/(np.pi**2)*np.exp(T)-2/(np.pi**2+2)*np.exp(tvec[k+1]))*np.cos(np.pi/2*xx_vec)*np.cos(np.pi/2*yy_vec)
# u_exact = np.clip((np.exp(T)-np.exp(tvec[k+1]))*np.cos(np.pi/2*xx_vec)*np.cos(np.pi/2*yy_vec),-alpha_bd,alpha_bd)
# adj_exact = beta*(np.exp(T)-np.exp(tvec[k+1]))*np.cos(np.pi/2*xx_vec)*np.cos(np.pi/2*yy_vec)

# YYex = y_exact.reshape(M,M)
# UUex = u_exact.reshape(M,M)
# PPex = adj_exact.reshape(M,M)

# fig = plt.figure(figsize = (15, 15))
# plt.title('Top: IPM solution, Middle: IPOPT solution, Bottom: Exact solution', fontsize=16)
# ax = fig.add_subplot(231, projection = '3d')
# ax.plot_surface(xx, yy, YY, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
# ax = fig.add_subplot(232, projection = '3d')
# ax.plot_surface(xx, yy, UU, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
# ax = fig.add_subplot(233, projection = '3d')
# ax.plot_surface(xx, yy, PP, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')

# ax = fig.add_subplot(234, projection = '3d')
# ax.plot_surface(xx, yy, YYex, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
# ax = fig.add_subplot(235, projection = '3d')
# ax.plot_surface(xx, yy, UUex, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
# ax = fig.add_subplot(236, projection = '3d')
# ax.plot_surface(xx, yy, PPex, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
# plt.show()
