# python3 -u ipgmres_time.py

from __future__ import print_function
from fenics import *
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import time
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D

import warnings
from scipy.linalg import get_lapack_funcs
from collections import deque

import pyamg
# conda activate fenicsproject
# conda install pyamg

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

# def d(y,c_NL=1/3):
#     return 0.0

# def d_prime(y,c_NL=1/3):
#     return 0.0

# def d_dblprime(y,c_NL=1/3):
#     return 0.0

def obj(x,c,Q,mu,u_a,u_b,A,b,bmerit=0.0):
    m = A.shape[0]
    u = x[m:]
    
    f = c.T @ x + 0.5*x.T @ Q @ x - mu*np.sum(np.log(u - u_a) + np.log(u_b - u))
                                              
    if abs(bmerit) > 1e-10:
        f += bmerit/2*np.linalg.norm(b - A @ x)**2
    return f
    
def del_f(x,c,Q,mu,u_a,u_b,A,b,bmerit=0.0):
    m = A.shape[0]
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
    
    y = np.zeros(n_p+m)
    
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

def _byprods2(y,zvs,m,n_p):
    
    # D_bndsatv2 is a matrix size (col,m)
    # col = zvs.shape[0]
    
    # computes     
    # y @ avs  with  y @ zvs  as a byproduct
    
    # xnew = np.zeros(3*m)#y @ v[:col+1,:]
    # Axmat = np.empty((col,3*m))#y @ avs[:col+1,:]
    Axnew = np.empty(n_p+m)
    
    # ximat = zvs * y[:,None]
    
    # xinew = np.sum(ximat,axis=0)    
    
    xinew = y @ zvs
    
    # zv = np.concatenate((q1,q2,xiphi1,xiphi2,xiP))
    
    # Axmat[:,:m] = ximat[:,:m] + ximat[:,2*m:3*m]
    # Axmat[:,m:2*m] = ximat[:,m:2*m] + ximat[:,5*m:] + ximat[:,3*m:4*m]
    # Axmat[:,2*m:] = ximat[:,4*m:5*m]
    
    # Axnew = np.sum(Axmat, axis=0)
    
    Axnew[:m] = xinew[:m] + xinew[n_p:n_p+m]
    Axnew[m:n_p] = xinew[m:n_p] + xinew[2*n_p+m:] + xinew[n_p+m:2*n_p]
    Axnew[n_p:] = xinew[2*n_p:2*n_p+m]
    
    return Axnew, xinew

def ipgmres(A, b, A_pde,Q,A1,A2,B1,B2,D_bnds,b_pde,theta_inv,r_P,r_D,r_mu,x_bar,s_bar,rho,u_a,u_b,cobj,mu,sigmamin,sigmamax,tol_new,alphatype,
          x0=None, *, rtol=1e-5, atol=0., restart=20, maxiter=500, M=None):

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
    m = A1.shape[0] # number of state vars
    m2 = A2.shape[0] # number of ctrl vars
    xi = 0.0
    Ax = 0.0
    n_p = m + m2 # number of primal var
    
    u = x_bar[m:]
    zetaa = r_mu[:m2]/(u - u_a)
    zetab = r_mu[m2:]/(u_b - u)
    thetaa = theta_inv[:m2]
    thetab = theta_inv[m2:]
    
    mu0 = mu
    pinf0 = np.linalg.norm(r_P)
    dinf0 = np.linalg.norm(r_D)
    
    zvs = np.zeros((restart+1,3*n_p))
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
            
            ### ------------------------------------------------------------------ new
            # # print('h',h[:2,:2])
            # if h[col, col] == 0: # should only be the last
            #     S[col] = 0
            
            # yt[col] = S[col] / h[col, col]
            # # print('ytb',yt[:2])
            # # subtract contributions from previous rows
            # for i in range(max(0, col-2), col):
            #     if i == col-1:
            #         print('first')
            #         # contribution from the previous row
            #         yt[i] -= yt[col] * h[col, i] / h[i, i]
            #     elif i == col-2:
            #         print('second')
            #         # contribution from two rows back
            #         yt[i] -= yt[col] * (h[col, i] - h[col-1,i] * h[i+1, i] / h[i+1, i]) / h[i, i]
            # print('count',presid / bnrm2)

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
        
        Axnew, xinew = _byprods2(y,zvs[:col+1,:],m,n_p)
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
        z_a = s_bar[:m2]
        z_b = s_bar[m2:]
        dz = np.concatenate((np.zeros(m), dz_a - dz_b))
        
        p_inf = np.linalg.norm(-r_P + alpha_x*xi_x)
        d_inf = np.linalg.norm(-r_D + alpha_s*(xi_adj - dz) + alpha_x*xi_Q)
        mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m2)
        # print(u/du)
        
        Ax += Axnew
        # Ax += y @ avs[:col+1, :]
        
        r = b - Ax
        # r2 = b - matvec(x)
        
        # ------------------------------------------------------------------------------
        
        rnorm = np.linalg.norm(r)
        print('gmres rnorm', rnorm)#, np.linalg.norm(r2))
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
    mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m2)
    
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

def prec_new(b,A1,A2,B1,B2,nt,dim_x,Kmats,D_t,vcyc): # sanity check, block triangular preconditioner
    # B1 = B1hat
    # A2 = A2hat
    
    m = A1.shape[0]
    n = A2.shape[0]
    b1 = b[:m]
    b2 = b[m:n+m]
    b3 = b[n+m:]
    # print(np.linalg.inv(A1).shape,np.linalg.inv(A2).shape)
    x3 = spla.spsolve(B1@ np.linalg.inv(A1.toarray()) @ B1.T + B2 @ np.linalg.inv(A2.toarray())@B2.T,b3)
    
    x2 = spla.spsolve(A2,b2 - B2.T @ x3)
    x1 = spla.spsolve(A1,b1 - B1.T @ x3)
    
    return np.concatenate((x1,x2,x3))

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

def chebyshev_semi_iteration_sparse(M, vec_in, Iter, lmax):
    """
    Chebyshev Semi-Iteration (sparse version)

    Parameters
    ----------
    M : scipy.sparse matrix (CSR/CSC recommended)
        Sparse square matrix (block diagonal / near diagonal)
    vec_in : ndarray
        Right-hand side vector
    Iter : int
        Number of iterations
    lmax : float
        Estimate of maximum eigenvalue

    Returns
    -------
    ndarray
        Approximate solution
    """

    # Ensure efficient format
    if not sp.isspmatrix_csr(M) and not sp.isspmatrix_csc(M):
        M = M.tocsr()

    ymid = np.zeros_like(vec_in)
    yold = np.zeros_like(vec_in)
    omega = 0.0

    lmin = 2.0 - lmax
    rho = (lmax - lmin) / (lmax + lmin)

    # Extract diagonal efficiently (does NOT densify matrix)
    Md = M.diagonal()
    Md = ((lmin + lmax) / 2.0) * Md

    for k in range(1, Iter + 1):

        if k == 2:
            omega = 1.0 / (1.0 - rho**2 / 2.0)
        else:
            omega = 1.0 / (1.0 - (omega * rho**2) / 4.0)

        # Sparse matvec
        r = vec_in - M.dot(ymid)

        # Elementwise diagonal preconditioner
        z = r / Md

        ynew = omega * (z + ymid - yold) + yold

        yold = ymid
        ymid = ynew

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
    # x2 = chebyshev_semi_iteration_sparse(A2,b2,Iter=1,lmax=1)
    # y = -b3 + B2 @ x2
    # z = inv_B1(nt,dim_x,Kmats,D_t,b1-y,vcyc)
    # x3 = inv_B1T(nt,dim_x,Kmats,D_t,y+B1@z,vcyc)
    # x1 = z + x3
    # s = spla.spsolve(B2+1e-10*sp.eye(B2.shape[0]),(A1+B1+B1.T)@x3)
    # x2 = r#-s
    
    y1 = inv_B1(nt,dim_x,Kmats,D_t,b3,vcyc)
    y3 = inv_B1T(nt,dim_x,Kmats,D_t,b1 - A1 @ y1,vcyc)
    # x2 = spla.spsolve(A2,b2 - B2.T @ y3)
    
    x2 = chebyshev_semi_iteration_sparse(A2, b2 - B2.T @ y3, Iter=3, lmax=1)
    # z1 = inv_B1(nt,dim_x,Kmats,D_t,B2 @ x2,vcyc)
    # x1 = y1 - z1
    # z2 = inv_B1T(nt,dim_x,Kmats,D_t,A1 @ z1,vcyc)
    # x3 = y3 + z2
    xx = np.concatenate((y1,x2,y3))
    # print(np.max(spla.eigs(A2)[0]))
    return xx

# def prec_new(b,A1,A2,B1,B2): # -M missing from constr
#     # B1 = B1hat
#     # A2 = A2hat
    
#     m = A1.shape[0]
#     n = A2.shape[0]
#     b1 = b[:m]
#     b2 = b[m:n+m]
#     b3 = b[n+m:]
    
#     y1 = spla.spsolve(B1,b3)
#     y3 = spla.spsolve(B1.T,b1 - A1 @ y1)
#     x2 = spla.spsolve(A2,b2 - B2.T @ y3)
    
#     # ztilde = spla.spsolve(B1,B2 @ x2)
#     # x1 = y1 - ztilde
#     # zhat = spla.spsolve(B1.T,A1 @ ztilde)
#     # x3 = b3 + zhat
#     # x3 = y3
    
#     # return np.concatenate((y1,x2,y3))
#     mat = sp.bmat([[A1, None, B1.T],
#                    [None, A2, B2.T],
#                    [B1, None, None]])
#     return spla.spsolve(mat,b)


def _prec_matching(y,n,m,J,Q11,Q22,Thetavec,At):
    x = np.zeros(3*m)
    
    M_tilde = Q11.diagonal()
    # Jdiag = -J.diagonal() # possibly negative sign
    Q22_diag = Q22.diagonal() + Thetavec
    M_hat = J.multiply(1/np.sqrt(Q22_diag) * np.sqrt(M_tilde))
    
    # ml = pyamg.smoothed_aggregation_solver(sp.csr_matrix(At + M_hat))
            
    # z = ml.solve(y[n:], tol = 0.0, maxiter = 5, cycle='V')
    z = spla.spsolve((At + M_hat),y[n:]) # better with just diagonal
    # print(np.linalg.norm(z))
    z = Q11 @ z
    x[n:] = spla.spsolve((At + M_hat).T,z)
    # x[n:] = ml.solve(z, tol = 0.0, maxiter = 5, cycle='V')
    
    x[:m] = chebyshev_semi_iteration_sparse(Q11,y[:m] - At @ x[n:],Iter=3,lmax=10)
    x[m:n] = chebyshev_semi_iteration_sparse(Q22+sp.diags(Thetavec),y[m:n] - J @ x[n:],Iter=3,lmax=10)
    return x

def Large_LinOpt(S, dim_x,dimu,nt,D_t,Kmats,J,Q11s,Q22,Thetavec):
    # define dimensions
    dim = nt*dim_x
    dimut = nt*dimu
    
    # linear operator
    op = np.zeros(dimut+2*dim)
    
    # ----------------------------- first timestep ------------------------------------

    n = 0
    Theta = sp.diags(Thetavec[n*dimu:(n+1)*dimu])
    
    # top blocks
    op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x]) - D_t.T @ (S[dim+dimut+(n+1)*dim_x:dim+dimut+(n+2)*dim_x])
    # middle blocks
    op[dim+n*dimu:dim+(n+1)*dimu] = (Q22 + Theta) @ S[dim+n*dimu:dim+(n+1)*dimu] + J.T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x])
    # bottom blocks
    op[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x] = Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dimu:dim+(n+1)*dimu])
    
    # ------------------------------- loop over N -------------------------------------

    for n in range(1,nt-1):
        Theta = sp.diags(Thetavec[n*dimu:(n+1)*dimu])
        
        # top blocks
        op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x]) - D_t.T @ (S[dim+dimut+(n+1)*dim_x:dim+dimut+(n+2)*dim_x])
        # middle blocks
        op[dim+n*dimu:dim+(n+1)*dimu] = (Q22 + Theta) @ S[dim+n*dimu:dim+(n+1)*dimu] + J.T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x])
        # bottom blocks
        op[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x] = -D_t @ (S[(n-1)*dim_x:n*dim_x]) + Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ (S[dim+n*dimu:dim+(n+1)*dimu])
    
    # ---------------------------- final timestep --------------------------------------

    n = nt-1
    Theta = sp.diags(Thetavec[n*dimu:(n+1)*dimu])
    
    # top blocks
    op[n*dim_x:(n+1)*dim_x] = Q11s[n] @ S[n*dim_x:(n+1)*dim_x] + Kmats[n].T @ (S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x])
    # middle blocks
    op[dim+n*dimu:dim+(n+1)*dimu] = (.5*Q22 + Theta) @ S[dim+n*dimu:dim+(n+1)*dimu] + J.T @ S[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x]
    # bottom blocks
    op[dim+dimut+n*dim_x:dim+dimut+(n+1)*dim_x] = -D_t @ (S[(n-1)*dim_x:n*dim_x]) + Kmats[n] @ (S[n*dim_x:(n+1)*dim_x]) + J @ S[dim+n*dimu:dim+(n+1)*dimu]
    
    return op

def _update_SQPt(n,n_u,nt,dt,y_,adj_,f_hat_0,y_hat_0,funcspace,y,v,bc,c_NL,fds):

    b = np.zeros(nt*n)
    c = np.zeros(nt*n+n_u)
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
        f_hat = dt*(f_hat_0[j]*v*dx + bfunc*v*dx + fds[j])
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

def IPM_SQPt(dim_x,dimu,nt,dt,f_hat_0,bbs,y_hat_0,u_a,u_b,V,y_func,v_func,beta,Mass,Massbc,Massu,bc,c_NL,uex,
            alphatype='line',tol=1e-6,maxiter=100,solver='exact',itstart=15,fix_tol=1e-8,
            tol_new=0.0,inner_show=False,outer_show=True,tolmax=None,tol0=None,restart=1000,maxinner=1000,vcycl=3):
    # n = nt*dim_x*2 #d_fenics.vector().get_local().shape[0]*2
    # m = nt*dim_x # n*nt
    # print('\n',m,'eq constraints,',n,'variables')

    # x = np.ones(n)*1e-2
    # # x = xex*.995
    # adj = np.zeros(m)
    # s = np.ones(n)*1e+3
    # z_vec = np.zeros(n)
    
    n_u = nt*dimu
    m = nt*dim_x
    n = m + n_u
    print('\n',m,'eq constraints,',n,'variables')

    x = np.ones(n)*1e-2
    # x = np.zeros(n)
    adj = np.zeros(m)
    s = np.ones(2*n_u)*1e+2
    # z_vec = np.zeros(2*n_u)

    # Set fixed parameters, see below.
    sigma1 = 0.1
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

    while iter < maxiter:
        iter = iter + 1
        # if outer_show:
            # print('\nIPM iter', iter)
        # tim.tik()
        
        # update matrices and rhs
        y = x[:m]
        u = x[m:]
        z_ua = s[:n_u]
        z_ub = s[n_u:]
        z_vec = np.concatenate((np.zeros(m), z_ua - z_ub)) # check use

        Kmats, Q11s, b, c = _update_SQPt(dim_x,n_u,nt,dt,y,adj,f_hat_0,y_hat_0,V,y_func,v_func,bc,c_NL,bbs)
        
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
            mu = ((u - u_a).T @ z_ua + (u_b - u).T @ z_ub)/(2*n_u)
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
        
        linop_A = lambda S: Large_LinOpt(S, dim_x,dimu,nt,D_t,Kmats,J,Q11s,Q22t,Thetavec)
        curlA = spla.LinearOperator((n+m,n+m), linop_A)
        
        # construct preconditioner
        # P_matc = lambda y: _prec_matching(y,n,m,Jl,Q11,Q22,Thetavec,At)
        # P = spla.LinearOperator((n+m,n+m), P_matc)
        
        # curlAA = sp.csc_matrix(sp.bmat([ [Q + sp.block_diag((sp.csc_matrix((m,m)),Theta)), A.T], [A, None] ]))
        # ranvec = np.random.random(2*m+n_u)
        # print(np.sum(curlA@ranvec-curlAA@ranvec > 1e-6))
        
        # tim.tok()
        # iters = []
        # def counter(residual):
        #     iters.append(residual)
        #     # print('count',residual)
        
        # mls = []
        # for k in range(nt):
        #     ml = pyamg.smoothed_aggregation_solver(Kmats[k])#+Q11s[k])
        #     mls.append(ml)
        # Pnew = lambda y: prec_new(y,Q11,Q22+Theta,At,Jl,nt,dim_x,mls,D_t,vcyc=vcycl)
        # P = spla.LinearOperator((3*m,3*m), Pnew)
        
        # lhsaff,infoo = spla.gmres(curlA,np.concatenate((-c - A.T @ adj - Q @ x, b - A @ x)),rtol=fix_tol, restart=restart, maxiter=maxinner, M=P,callback_type='legacy', callback=counter)
        
        # dxxaff = lhsaff[:n]
        # # dadjaff = lhsaff[n:] # dual step
        # dz_uaaff = -z_ua * dxxaff[m:]/(u - u_a) - z_ua
        # dz_ubaff = z_ub * dxxaff[m:]/(u_b - u) - z_ub
        # dsaff = np.concatenate((dz_uaaff, dz_ubaff))
        
        # alpha_xaff,alpha_saff = get_alpha(x,s,dxxaff,dsaff,m,1.0,u_a,u_b,c,Q,0.0,A,b,alphatype=None)
        # condi = dxxaff[m:]/(u_b-x[m:]) > .5
        # print('condi',condi.sum())
        # xaff = x + alpha_xaff * dxxaff
        # # adj = adj + alpha_s * dadj
        # saff = s + alpha_saff * dsaff
        
        # uaff = xaff[m:]
        # z_uaaff = saff[:m]
        # z_ubaff = saff[m:]
        # # z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))
        
        # # xinf = np.linalg.norm(A @ x - b)
        # # sinf = np.linalg.norm(A.T @ adj - z_vec + c + Q @ x)
        # # muold = mu.copy()
        # muaff = ((uaff - u_a).T @ z_uaaff + (u_b - uaff).T @ z_ubaff)/n
        
        
        
        
        if tolmax and tol0 is not None:
            vartol = max(tolmax,mu/mu0*tol0)
            fix_tol = vartol
            
        if solver == 'ipgmres':
            
            r_P = -(A @ x - b)
            r_D = -(A.T @ adj - z_vec + c + Q @ x)
            r_mu = np.concatenate((mu - z_ua*(u - u_a),mu - z_ub*(u_b - u)))
            theta_inv = np.concatenate((z_ua/(u - u_a), z_ub/(u_b - u)))
            
            mls = []
            for k in range(nt):
                ml = pyamg.smoothed_aggregation_solver(Kmats[k])#+Q11s[k])
                mls.append(ml)
            
            Pnew = lambda y: prec_new(y,Q11,Q22+Theta,At,Jl,nt,dim_x,mls,D_t,vcyc=vcycl)
            P = spla.LinearOperator((2*m+n_u,2*m+n_u), Pnew)
            
            # D_bnds = sp.block_diag((sp.csc_matrix((m,m)),Theta))
            # exactA = sp.csc_matrix(sp.bmat([ [Q + D_bnds, A.T], [A, None] ]))
            # np.random.seed(0)
            # xx = np.random.rand(m)*2-1
            # print('hrer',np.linalg.norm((P @ xx - spla.spsolve(exactA,xx))))
            # print(np.linalg.norm(Q11@xx)/np.linalg.norm(xx),np.linalg.norm((Q22+Theta)@xx)/np.linalg.norm(xx),np.linalg.norm(At@xx)/np.linalg.norm(xx),np.linalg.norm(Jl@xx)/np.linalg.norm(xx))
            # break
            lhs, ds, p_inf, d_inf, mu1, alpha_x, alpha_s,itn = ipgmres(curlA,rhs, A,Q,Q11,Q22,At,Jl,Theta,b,theta_inv,r_P,r_D,r_mu,
                x,s,rho,u_a,u_b,c,mu,sigmamin,sigmamax,tol_new,alphatype,M=P, rtol=fix_tol,restart=restart,maxiter=maxinner)
            # print(np.linalg.norm(lhs))
            
            dxx = lhs[:n]
            dadj = lhs[n:] # dual step
            
            
            condi = dxx[m:]/(u_b-x[m:]) > .5
            
            dz_uaaff = -z_ua * dxx[m:]/(u - u_a) - z_ua
            dz_ubaff = z_ub * dxx[m:]/(u_b - u) - z_ub
            dsaff = np.concatenate((dz_uaaff, dz_ubaff))
            alpha_xaff,alpha_saff = get_alpha(x,s,dxx,dsaff,m,1.0,u_a,u_b,c,Q,0.0,A,b,alphatype=None)
            # condi = dxxaff[m:]/(u_b-x[m:]) > .5
            print('condi',condi.sum())
            xaff = x + alpha_xaff * dxx
            # adj = adj + alpha_s * dadj
            saff = s + alpha_saff * dsaff
            
            uaff = xaff[m:]
            z_uaaff = saff[:n_u]
            z_ubaff = saff[n_u:]
            # z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))
            
            # xinf = np.linalg.norm(A @ x - b)
            # sinf = np.linalg.norm(A.T @ adj - z_vec + c + Q @ x)
            # muold = mu.copy()
            muaff = ((uaff - u_a).T @ z_uaaff + (u_b - uaff).T @ z_ubaff)/(2*n_u)
                        
            # Make step
            x = x + alpha_x * dxx
            adj = adj + alpha_s * dadj
            s = s + alpha_s * ds

            # indic = lhs[m:n]/u
            # plt.plot(indic[x[m:n] > u_b-1e-6],marker='o',label='change')
            # plt.plot(x[m:n][x[m:n] > u_b-1e-6],linestyle='--',label='u')
            # plt.legend()
            # plt.show()
            
            # print(p_inf)
            # print(d_inf)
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
                P = spla.LinearOperator((2*m+n_u,2*m+n_u), Pnew)
                                    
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
            # print('old',alpha_x,alpha_s)
            # condi = (x[m:] > u_b-1e-2)
            # if iter > 10:
            #     tolr = 1-.9*(1-tolr)
            condi = dxx[m:]/(u_b-x[m:]) > .5
            
            dz_uaaff = -z_ua * dxx[m:]/(u - u_a) - z_ua
            dz_ubaff = z_ub * dxx[m:]/(u_b - u) - z_ub
            dsaff = np.concatenate((dz_uaaff, dz_ubaff))
            alpha_xaff = 1.0
            alpha_saff = get_alpha(x,s,dxx,dsaff,m,1.0,u_a,u_b,c,Q,0.0,A,b,alphatype=None)[1]
            # alpha_saff = 1.0
            # condi = dxxaff[m:]/(u_b-x[m:]) > .5
            condition = ds/s > -.95
            # print('alpha',alpha_xaff,alpha_saff)
            print('condi',condi.sum())
            # print('condition',condition.sum())
            
            xaff = x + alpha_xaff * dxx
            saff = s + alpha_saff * dsaff
            saff[condition] = (s + dsaff)[condition] # full step, u is a the bound so s just needs to be non-zero
            
            uaff = xaff[m:]
            z_uaaff = saff[:n_u]
            z_ubaff = saff[n_u:]
            # z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))
            
            # xinf = np.linalg.norm(A @ x - b)
            # sinf = np.linalg.norm(A.T @ adj - z_vec + c + Q @ x)
            # muold = mu.copy()
            muaff = ((uaff - u_a).T @ z_uaaff + (u_b - uaff).T @ z_ubaff)/(2*n_u)
            # print(tolr)
            # print(np.max(x[m:]), np.sum(condi))
            # print('dx',np.min(dxx[m:]/(u_b-x[m:])),np.max(dxx[m:]/(u_b-x[m:])),np.sum(condi))
            # print('corresp ds',(dz_ub/s[m:])[np.argmin(dxx[m:]/(u_b-x[m:]))],(dz_ub/s[m:])[np.argmax(dxx[m:]/(u_b-x[m:]))])
            # print('ds min max',np.min(ds[m:]/s[m:]),np.max(ds[m:]/s[m:]),np.sum(ds[m:]/s[m:]>-.45))
            
            # plt.plot(dxx[m:]/(u_b-x[m:]), label='sol')
            # plt.plot(ds[m:]/s[m:], label='ds/s')
            # plt.legend()
            # plt.show()
            
            # if iter == 7:
            #     condi = condii
            #     print(np.sum(condi))
            # elif iter == 22:
            #     print(np.sum(condi*condii))
            
            # if iter == 7:
                
                # alpha_x,alpha_s = get_alpha(x,s,dxx,ds,m,rho,u_a,u_b,c,Q,mu,A,b,alphatype=alphatype)
            #     xu = x[m:].copy()
                # ncond = ~condi
                # uin = x[m:][ncond]
                # duin = dxx[m:][ncond]
                # Determine primal and dual step lengths
                # alpha_12 = -1/min(np.append(-np.divide(duin, uin - u_a) + 1e-15,-1))
                # alpha_22 = -1/min(np.append(np.divide(duin, u_b - uin) + 1e-15,-1))
                # alphamax_x2 = min(alpha_12,alpha_22)
                # alpha_xu = rho * alphamax_x2
                
                # xu[ncond] = uin + alpha_xu * duin
                # xu[xu < u_a+1e-2] = u_a * np.ones(np.sum(xu < u_a+1e-2)) + 1e-4
                # xu[condii] = u_b * np.ones(np.sum(xu > u_b-1e-2)) - 1e-4
                
                # alpha_xx,alpha_ss = get_alpha(np.concatenate((x[:m],xu)),s,dxx,ds,m,rho,u_a,u_b,c,Q,mu,A,b,alphatype=alphatype)
                # print('new',alpha_xx, alpha_ss)
                # Make step
            # plt.plot(dxx[m:]/(u_b-x[m:]), label='new calc')
            # plt.show()
                # alphamax_s1 = -1/min(np.append(np.divide(ds, s) + 1e-15,-1))
                # alphamax_s2 = -1/min(np.append(np.divide(ds[m:][ncond], s[m:][ncond]) + 1e-15,-1))
                # print('\ns alpha',alphamax_s1,alphamax_s2)
                
            # if iter == 15:
                # plt.plot(x[m:], label='ipm step')
                
            x = x + alpha_x * dxx            
            adj = adj + alpha_s * dadj
            s = s + alpha_s * ds
            
            # if np.sum(condii) > 0: # take only the largest 10 values that satisfy the ratio condition. Better to change the tolerance itself
            #     # By setting variables to the bound...
            #     # - the relative error is only better in some iterations, esp not towards the end
            #     # - the primal infeasibilty gets worse, esp towards the end
            #     nrchanges = int(np.floor(m*.05)) # percentage of number of bounds
            #     true_idx = np.where(condii)[0]
            #     condii = np.zeros_like(condii, dtype=bool)
            #     if true_idx.size <= nrchanges:
            #         condii[true_idx] = True
            #     else:
            #         condii[true_idx[np.argsort(condii[true_idx])[-nrchanges:]]] = True
                    
                    
            #     # vals = dxx[m:] / (u_b - x[m:])
            #     # condii = np.zeros_like(vals, dtype=bool)
            #     # condii[np.argpartition(vals, -100)[-100:]] = True
                
            #     xu = x[m:].copy()
            #     xu[condii] = u_b * np.ones(np.sum(condii))
            #     # usol = np.load('u.npy')
            #     # resAxb = np.load('res.npy')
            #     # plt.plot(resAxb,label='final res')
            #     # plt.plot(A @ np.concatenate((x[:m],xu)) - b,label='new res')
            #     # print('new pinf',np.linalg.norm(A @ np.concatenate((x[:m],xu)) - b))
            #     plt.plot(uex-x[m:], label='true',marker='.')
            #     plt.plot(uex-xu, label='bnd',linestyle='--')
            #     # plt.plot(x[m:], label='ipm')
            #     plt.legend()
            #     plt.show()
            #     usol = uex
            #     print(np.linalg.norm(usol-xu)/np.linalg.norm(usol)-np.linalg.norm(usol-x[m:])/np.linalg.norm(usol))
                # x[m:] *= (u_b-1e-4)/np.max(x[m:])
                # from scipy.ndimage import gaussian_filter

                # mask = condii.astype(float)
                # smooth_mask = gaussian_filter(mask, sigma=.1)  # adjust sigma

                # target = u_b - 1e-4
                # x[m:] = (1 - smooth_mask) * x[m:] + smooth_mask * target
                
                # plt.plot(x[m:], label='new step')
                # plt.legend()
                # plt.show()
                
            
                # print(np.linalg.norm(x[m:]-xu)/np.linalg.norm(x[m:]))
            # print(np.min(s),np.max(s))
                # x[m:] = xu
                # break
                
            
            # possibly alter infeasibilities here with a reduced number of variables
            
            u = x[m:]
            z_ua = s[:n_u]
            z_ub = s[n_u:]
            z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))
            
            xinfvec = A @ x - b
            sinfvec = A.T @ adj - z_vec + c + Q @ x
            mu = ((u - u_a).T @ z_ua + (u_b - u).T @ z_ub)/(2*n_u)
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
        
        

        # Print the values
        if outer_show:
            print(f'{iter}\t{xinf:8.2e}\t{sinf:8.2e}\t{mu:8.2e}\t{itn}')
        
        
        # Check for termination. We have found a sufficiently accurate
        # solution if the relative primal residual, the relative dual
        # residual and the duality measure are all below tol.
        test1 = xinf/xinf0
        test2 = sinf/sinf0
        
        if (test1 < tol) and (test2 < tol) and (abs(mu) < tol):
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
            
            sigma = max(1 - alpha_x, 1 - alpha_s)
                
            print('sigma', sigma)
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
    # if solver=='ipminres':
    # print(f'avg, last, total inner iter: {int(np.round(np.mean(iter_inner),0))}, {iter_inner[-1]}, {np.sum(iter_inner)}')

    return x, adj, s, xinf, sinf, mu, iter, iter_inner


set_log_level(40)
beta = 1e-3
c_NL = 1/3
T = 1
alpha_bd = .8#(np.exp(T)-1)*.5
u_a = -alpha_bd
u_b = alpha_bd
Mvec = np.array([10,15])
errors = []

for M in Mvec:
    dim_x = M**2
    Nt = 5*M
    Dt = T/Nt

    # Create mesh and define function space
    # mesh = RectangleMesh(Point(-1,-1),Point(1,1),M-1,M-1)
    mesh = UnitSquareMesh(M-1, M-1)
    V = FunctionSpace(mesh, 'P', 1)
    y_soln_func = Function(V)
    coordinates = mesh.coordinates()
    v2d = vertex_to_dof_map(V)
    d2v = dof_to_vertex_map(V)
    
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
    dimu = len(boundary_dofs)
    
    bc = DirichletBC(V, Constant(0.0), boundaries, 2)
    
    print('\nNumber of variables:', 2*Nt*(len(boundary_dofs)+dim_x),'space 1D:',M,'timesteps:',Nt)
    
    # ------------------------------------------------------------------
    # Matrices
    # ------------------------------------------------------------------

    # Define variational problem
    y_func = TrialFunction(V)
    v_func = TestFunction(V)
    # bc = DirichletBC(V, 0.0, DomainBoundary())
    
    dummy = inner(Constant(0.0),v_func)*dx
    
    Mg = as_backend_type(assemble(y_func*v_func*ds(1))).mat()
    

    # assemble mass matrix
    # fmat = assemble(y_func*v_func*dx)#+inner(grad(y_func), grad(v_func))*dx)
    # mat = as_backend_type(fmat).mat()
    # Mmass = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    
    # mat = as_backend_type(assemble_system(Dt*y_func*v_func*dx,dummy,bc)[0]).mat()
    # Mmass = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    matbc = as_backend_type(assemble_system(y_func*v_func*dx,dummy,bc)[0]).mat()
    Massbc = sp.csr_matrix(matbc.getValuesCSR()[::-1], shape=matbc.size)
    
    Massu = sp.csr_matrix(Mg.getValuesCSR()[::-1], shape=Mg.size)
    # nsbdy_dofs = list(bc.get_boundary_values().keys())
    # Massu.setdiag(np.where(np.isin(np.arange(Massu.shape[0]), nsbdy_dofs), 0.0, Massu.diagonal()))
    # Massu.eliminate_zeros() # ---------- not relevant because u does not involve the NS boundary anyway, ds(1) limits it to EW
    Massu = Massu[:,boundary_dofs]
    Msquare = Massu[boundary_dofs]
    
    # print(Massu.todense())

    # bc.apply(fmat)
    # matbc = as_backend_type(fmat).mat()
    # Massbc = sp.csr_matrix(matbc.getValuesCSR()[::-1], shape=mat.size)
    
    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------
    
    # exact soln
    V_elt = V.ufl_element()
    bs = []
    bbs = []
    cs = []
    gradcs = []
    yexs = []
    # gradcs = []

    tvec = np.linspace(0,T,Nt+1)
    y0 = Expression('(exp(T)-exp(t))/(exp(T)-1)*1/pi*sin(pi*x[0])*sin(pi*x[1])', element=V_elt,T=float(T),t=float(tvec[0]))
    
    xx_vec = coordinates[:,0]
    yy_vec = coordinates[:,1]
    u_exact = np.empty((Nt,dim_x))

    for j in range(1,Nt+1):
        u_exact[j-1] = np.clip((np.exp(T)-np.exp(tvec[j]))*np.cos(np.pi/2*xx_vec)*np.cos(np.pi/2*yy_vec),-alpha_bd,alpha_bd)[d2v]

        yext = Expression('(exp(T)-exp(t))/(exp(T)-1)*1/pi*sin(pi*x[0])*sin(pi*x[1])', element=V_elt,T=float(T),
                        t=float(tvec[j]))
        # u_exact_func = Expression('fmax(fmin((exp(T)-exp(t))*cos(pi/2*x[0])*cos(pi/2*x[1]),alpha),-alpha)', element=V_elt, alpha=float(alpha_bd),
        #                 T=float(T),
        #                 t=float(tvec[j]))
        phiext = Expression('-beta*(exp(T)-exp(t))/(exp(T)-1)*sin(pi*x[1])', element=V_elt,T=float(T),
                        t=float(tvec[j]),beta=float(beta))

        # fhat = Constant(0.0) #
        fhat = Expression('-exp(t)/(exp(T)-1)*1/pi*sin(pi*x[0])*sin(pi*x[1])', element=V_elt, alpha=alpha_bd,T=T,t=tvec[j]) + 2*np.pi**2*yext + d(yext,c_NL)
        # fhat = -u_exact_func + Expression(
        #                 '(exp(T)-exp(t))*cos(pi/2*x[0])*cos(pi/2*x[1])',
        #                 element=V_elt,
        #                 alpha=float(alpha_bd),
        #                 T=float(T),
        #                 t=float(tvec[j])) + d(yext, c_NL)

        if j == 1:
            fhat += 1/Dt*y0
        # adj rhs
        y_hat = Expression('-beta*exp(t)/(exp(T)-1)*sin(pi*x[1])', element=V_elt,T=float(T),
                        t=float(tvec[j]),beta=float(beta)) + np.pi**2*phiext + d_prime(yext,c_NL)*phiext + yext
        
        # grad_c = beta*u_exact_func - phiext
        
        # gradcs.append(grad_c)
        yexs.append(yext)
        bs.append(fhat)
        cs.append(y_hat)
        
        g = Expression(
            "-(exp(T)-exp(t))/(exp(T)-1)*sin(pi*x[1]) < -alpha ? -(exp(T)-exp(t))/(exp(T)-1)*sin(pi*x[1])+alpha : 0.0",
            element=V.ufl_element(),
            T=float(T),alpha=alpha_bd,t=float(tvec[j])
        )
        bbs.append(g*v_func*ds(1))
    
    # f = [bs,bbs]
    
    x,adj,s,pinf,dinf,mu,ipm_iters,iter_inner = IPM_SQPt(dim_x,dimu,Nt,Dt,bs,bbs,cs,u_a,u_b,V,y_func,v_func,beta,Msquare,Massbc,Massu,bc,c_NL,u_exact.flatten(),solver='exact',tol_new=.1,
                                                         alphatype=None,tol=1e-8,restart=1000,fix_tol=1e-6,maxiter=30,maxinner=500,vcycl=3)
    # print(np.max(x[Nt*dim_x:]),np.min(x[Nt*dim_x:]))
    print('total inner its:',sum(iter_inner))
    print('avg inner its:',np.mean(iter_inner))
    print('norm of solution',np.linalg.norm(x))
    # xltol = np.load('u.npy')
    # print('solution error',np.linalg.norm(x[:Nt*dim_x]-xltol[:Nt*dim_x])/np.linalg.norm(xltol[:Nt*dim_x]))

    # np.save('sol100new.npy',x)
    e_fenics = np.zeros(Nt)
    for k in range(Nt-1):
    # compute L2 norm of global errorh
    # using fenics errornorm
        y_exact_func = interpolate(yexs[k], V)
        y_soln_func.vector()[:] = x[dim_x*k:dim_x*(k+1)]
        e_fenics[k] = errornorm(y_exact_func, y_soln_func)

    max_norm2 = np.max(e_fenics)
    print('Fenics |e|_2 =' , max_norm2)
    errors.append(max_norm2)
    
fig, ax = plt.subplots(figsize = (8, 5))
dx_vec = 1/Mvec
ax.plot(dx_vec, errors, label = r'$||e||_2$ Fenics') # fenics 2-norm
# ax.plot(dx_vec, e, label = r'$||e||_2 $') # 2-norm
ax.plot(dx_vec, dx_vec**2, linestyle = '--', label = r'$\Delta x^2$') # 2e-8

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'$\Delta x$', fontsize = 18)
ax.set_ylabel('error norm', fontsize = 18)
plt.xticks(fontsize = 16)
plt.yticks(fontsize = 16)
ax.legend(loc = 'lower right', fontsize = 12)

plt.tight_layout()
# plt.savefig('ipm_errnorm.eps')

plt.show()

# from IPython.display import HTML
from matplotlib.animation import FuncAnimation

# reshape solution to (Nt, M, M)
# utime_ipopt = x_opt[dim_x*Nt:].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
utime_ipm = np.zeros((Nt,dim_x))
utime_ipm[:,boundary_dofs] = x[dim_x*Nt:].reshape((Nt, dimu))
utime_ipm = utime_ipm[:, v2d].reshape((Nt, M, M))

# adjtime_ipopt = info['mult_g'].reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))
# adjtime_ipm = adj.reshape((Nt, dim_x))[:, v2d].reshape((Nt, M, M))

# adjtime_ipoptfd = info['mult_g'].reshape((Nt, dim_x)).reshape((Nt, M, M))

# grid
xx_vec = coordinates[:,0]
yy_vec = coordinates[:,1]
# x = np.linspace(-L, 3*L, M)
# y = np.linspace(-L, 3*L, M)
# X_grid, Y_grid = np.meshgrid(xx, yy)
xx = xx_vec.reshape(M,M)
yy = yy_vec.reshape(M,M)

# y_exact_mat = (2/(np.pi**2)*np.exp(T) - 2/(np.pi**2 + 2)*np.exp(t3d)) * np.cos(np.pi/2 * X3d) * np.cos(np.pi/2 * Y3d)
tvec = np.linspace(0, T, Nt+1)  # shape (Nt+1,)
t = tvec[1:]  
t3d = t[:, None, None]   # shape (Nt, 1, 1)
X3d = xx[None, :, :]      # shape (1, M, M)
Y3d = yy[None, :, :]      # shape (1, M, M)
utime_exact = np.clip((np.exp(T) - np.exp(t3d)) * np.cos(np.pi/2 * X3d) * np.cos(np.pi/2 * Y3d),-alpha_bd, alpha_bd)
# adjtime_exact = beta*(np.exp(T)-np.exp(t3d))*np.cos(np.pi/2*X3d)*np.cos(np.pi/2*Y3d)

# np.save('u9exact.npy',utime_exact)
soln_time = utime_ipm


# create figure
# fig = plt.figure(figsize=(8,6))
# ax = fig.add_subplot(111, projection='3d')

# plot initial surface
# surf = ax.plot_surface(xx, yy, soln_time[0], cmap='viridis')

def update(frame):
    ax.clear()
    ax.plot_surface(xx, yy, soln_time[frame], cmap='viridis')
    ax.set_zlim(np.min(soln_time), np.max(soln_time))
    ax.set_title(f'Time step {frame+1}/{Nt}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('solution')
    return []

# store FuncAnimation to avoid garbage collection
# ani = FuncAnimation(fig, update, frames=Nt, interval=100)

# ani.save("ubdy.gif", writer='pillow', fps=10)



k = 0

y_ipm = x[k*dim_x:(k+1)*dim_x][v2d]
u_ipm = np.zeros(dim_x)
u_ipm[boundary_dofs] = x[dim_x*Nt+dimu*k:dim_x*Nt+dimu*(k+1)]
# u_ipm = x[Nt*dim_x+k*dim_x:Nt*dim_x+(k+1)*dim_x][v2d]
adj_ipm = adj[k*dim_x:(k+1)*dim_x][v2d]

YY = y_ipm.reshape(M,M)
UU = u_ipm[v2d].reshape(M,M)
PP = adj_ipm.reshape(M,M)

u_exact = np.zeros(dim_x)
bdy = d2v[boundary_dofs]
y_exact = 1/np.pi*(np.exp(T)-np.exp(tvec[k+1]))/(np.exp(T)-1)*np.sin(np.pi*xx_vec)*np.sin(np.pi*yy_vec)
u_exact[bdy] = np.clip(-(np.exp(T)-np.exp(tvec[k+1]))/(np.exp(T)-1)*np.sin(np.pi*yy_vec[bdy]),-alpha_bd,alpha_bd)
adj_exact = -beta*(np.exp(T)-np.exp(tvec[k+1]))/(np.exp(T)-1)*np.sin(np.pi*yy_vec)

YYex = y_exact.reshape(M,M)
UUex = u_exact.reshape(M,M)
PPex = adj_exact.reshape(M,M)

fig = plt.figure(figsize = (15, 15))
plt.title('Top: IPM solution, Middle: IPOPT solution, Bottom: Exact solution', fontsize=16)
ax = fig.add_subplot(231, projection = '3d')
ax.plot_surface(xx, yy, YY, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
ax = fig.add_subplot(232, projection = '3d')
ax.plot_surface(xx, yy, UU, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
ax = fig.add_subplot(233, projection = '3d')
ax.plot_surface(xx, yy, PP, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')

ax = fig.add_subplot(234, projection = '3d')
ax.plot_surface(xx, yy, YYex, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
ax = fig.add_subplot(235, projection = '3d')
ax.plot_surface(xx, yy, UUex, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
ax = fig.add_subplot(236, projection = '3d')
ax.plot_surface(xx, yy, PPex, cmap = cm.RdBu, linewidth = 0.5, edgecolors = 'k')
plt.show()