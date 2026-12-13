from __future__ import print_function
from fenics import *
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import stats
import time
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import scipy.optimize as scop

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

# def d(y,c_NL=1/3):
#     return -y + c_NL*y**3

# def d_prime(y,c_NL=1/3):
#     return -1 + 3*c_NL*y**2

# def d_dblprime(y,c_NL=1/3):
#     return 3*c_NL*2*y

def d(y,c_NL=1/3):
    return 0.0

def d_prime(y,c_NL=1/3):
    return 0.0

def d_dblprime(y,c_NL=1/3):
    return 0.0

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


def _make_system(A, M, x0, b):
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

    def postprocess(x):
        return x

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

    return A, M, x, b, postprocess


def minres_custom(A, b, x0=None, *, rtol=1e-5, shift=0.0, maxiter=None,
           M=None, callback=None, show=False, check=False):

    A, M, x, b, postprocess = _make_system(A, M, x0, b)

    matvec = A.matvec
    psolve = M.matvec

    first = 'Enter minres.   '
    last = 'Exit  minres.   '

    n = A.shape[0]

    if maxiter is None:
        maxiter = 5 * n

    msg = [' beta2 = 0.  If M = I, b and x are eigenvectors    ',   # -1
            ' beta1 = 0.  The exact solution is x0          ',   # 0
            ' A solution to Ax = b was found, given rtol        ',   # 1
            ' A least-squares solution was found, given rtol    ',   # 2
            ' Reasonable accuracy achieved, given eps           ',   # 3
            ' x has converged to an eigenvector                 ',   # 4
            ' acond has exceeded 0.1/eps                        ',   # 5
            ' The iteration limit was reached                   ',   # 6
            ' A  does not define a symmetric matrix             ',   # 7
            ' M  does not define a symmetric matrix             ',   # 8
            ' M  does not define a pos-def preconditioner       ']   # 9

    if show:
        print(first + 'Solution of symmetric Ax = b')
        print(first + f'n      =  {n:3g}     shift  =  {shift:23.14e}')
        print(first + f'itnlim =  {maxiter:3g}     rtol   =  {rtol:11.2e}')
        print()

    istop = 0
    itn = 0
    Anorm = 0
    Acond = 0
    rnorm = 0
    ynorm = 0

    xtype = x.dtype

    eps = np.finfo(xtype).eps

    # Set up y and v for the first Lanczos vector v1.
    # y  =  beta1 P' v1,  where  P = C**(-1).
    # v is really P' v1.

    if x0 is None:
        r1 = b.copy()
    else:
        r1 = b - A@x
    y = psolve(r1)

    beta1 = np.inner(r1, y)

    if beta1 < 0:
        raise ValueError('indefinite preconditioner')
    elif beta1 == 0:
        return (postprocess(x), 0)

    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        x = b
        return (postprocess(x), 0)

    beta1 = sqrt(beta1)

    if check:
        # are these too strict?

        # see if A is symmetric
        w = matvec(y)
        r2 = matvec(w)
        s = np.inner(w,w)
        t = np.inner(y,r2)
        z = abs(s - t)
        epsa = (s + eps) * eps**(1.0/3.0)
        if z > epsa:
            raise ValueError('non-symmetric matrix')

        # see if M is symmetric
        r2 = psolve(y)
        s = np.inner(y,y)
        t = np.inner(r1,r2)
        z = abs(s - t)
        epsa = (s + eps) * eps**(1.0/3.0)
        if z > epsa:
            raise ValueError('non-symmetric preconditioner')

    # Initialize other quantities
    oldb = 0
    beta = beta1
    dbar = 0
    epsln = 0
    qrnorm = beta1
    phibar = beta1
    rhs1 = beta1
    rhs2 = 0
    tnorm2 = 0
    gmax = 0
    gmin = np.finfo(xtype).max
    cs = -1
    sn = 0
    w = np.zeros(n, dtype=xtype)
    w2 = np.zeros(n, dtype=xtype)
    r2 = r1

    if show:
        print()
        print()
        print('   Itn     x(1)     Compatible    LS       norm(A)  cond(A) gbar/|A|')

    while itn < maxiter:
        itn += 1

        s = 1.0/beta
        v = s*y

        y = matvec(v)
        y = y - shift * v

        if itn >= 2:
            y = y - (beta/oldb)*r1

        alfa = np.inner(v,y)
        y = y - (alfa/beta)*r2
        r1 = r2
        r2 = y
        y = psolve(r2)
        oldb = beta
        beta = np.inner(r2,y)
        if beta < 0:
            raise ValueError('non-symmetric matrix')
        beta = np.sqrt(beta)
        tnorm2 += alfa**2 + oldb**2 + beta**2

        if itn == 1:
            if beta/beta1 <= 10*eps:
                istop = -1  # Terminate later

        # Apply previous rotation Qk-1 to get
        #   [deltak epslnk+1] = [cs  sn][dbark    0   ]
        #   [gbar k dbar k+1]   [sn -cs][alfak betak+1].

        oldeps = epsln
        delta = cs * dbar + sn * alfa   # delta1 = 0         deltak
        gbar = sn * dbar - cs * alfa   # gbar 1 = alfa1     gbar k
        epsln = sn * beta     # epsln2 = 0         epslnk+1
        dbar = - cs * beta   # dbar 2 = beta2     dbar k+1
        root = np.linalg.norm([gbar, dbar])
        Arnorm = phibar * root

        # Compute the next plane rotation Qk

        gamma = np.linalg.norm([gbar, beta])       # gammak
        gamma = max(gamma, eps)
        cs = gbar / gamma             # ck
        sn = beta / gamma             # sk
        phi = cs * phibar              # phik
        phibar = sn * phibar              # phibark+1

        # Update  x.

        denom = 1.0/gamma
        w1 = w2
        w2 = w
        w = (v - oldeps*w1 - delta*w2) * denom
        x = x + phi*w

        # Estimate various norms and test for convergence.
        if np.linalg.norm(b - A@x) < rtol*np.linalg.norm(b):
            # print('rel res', np.linalg.norm(b - A@x)/np.linalg.norm(b))
            break

    if show:
        print()
        print(last + f' istop   =  {istop:3g}               itn   ={itn:5g}')
        print(last + msg[istop+1])

    if istop == 6:
        info = 'maxiter'
    else:
        info = itn

    return (postprocess(x),info)

def _byprods(v,A1,A2,B1,B2,D_bnds,m,n_p):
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
    # xiphi = np.concatenate((xiphi1, xiphi2))
    
    # zv = np.concatenate((xiQ,xiP,xiphi1,xiphi2))
    zv = np.concatenate((q1,q2,xiphi1,xiphi2,xiP))
    
    y[:m] = q1 + xiphi1
    y[m:n_p] = q2 + D_bnds @ v2 + xiphi2
    y[n_p:] = xiP
    
    return y, zv

def ipminresI(A,b, A_pde,Q,A1,A2,B1,B2,D_bnds,b_pde,theta_inv,r_P,r_D,r_mu,\
             x_bar,s_bar,rho,u_a,u_b,c,mu,sigmamin,sigmamax,tol_new,\
             alphatype=None,x0=None, maxiter=500, M=None, rtol=1e-5):

    A, M, x, b, postprocess = _make_system(A, M, x0, b)

    matvec = A.matvec
    psolve = M.matvec

    n = A.shape[0]

    if maxiter is None:
        maxiter = 5 * n

    istop = 0
    itn = 0

    xtype = x.dtype

    eps = np.finfo(xtype).eps

    # Set up y and v for the first Lanczos vector v1.
    # y  =  beta1 P' v1,  where  P = C**(-1).
    # v is really P' v1.

    if x0 is None:
        r1 = b.copy()
    else:
        r1 = b - A@x
    y = psolve(r1)
    
    r0 = np.linalg.norm(r1)

    beta1 = np.inner(r1, y)

    if beta1 < 0:
        raise ValueError('indefinite preconditioner')
    elif beta1 == 0:
        return (postprocess(x), 0)

    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        x = b
        return (postprocess(x), 0)

    beta1 = np.sqrt(beta1)

    # Initialize other quantities
    oldb = 0
    beta = beta1
    dbar = 0
    epsln = 0
    phibar = beta1
    rhs1 = beta1
    rhs2 = 0
    tnorm2 = 0
    gmax = 0
    gmin = np.finfo(xtype).max
    cs = -1
    sn = 0
    w = np.zeros(n, dtype=xtype)
    w2 = np.zeros(n, dtype=xtype)
    r2 = r1
    
    # initialize IPM quantities
    wv = 0
    w2v = 0
    xi = 0
    m = A1.shape[0]
    n_p = 2*m
    u = x_bar[m:]
    zetaa = r_mu[:m]/(u - u_a)
    zetab = r_mu[m:]/(u_b - u)
    thetaa = theta_inv[:m]
    thetab = theta_inv[m:]
    mu0 = mu
        
    pinf0 = np.linalg.norm(r_P)
    dinf0 = np.linalg.norm(r_D)

    while itn < maxiter:
        itn += 1

        s = 1.0/beta
        v = s*y

        # y = matvec(v)
        
        y, zv = _byprods(v,A1,A2,B1,B2,D_bnds,m,n_p)

        if itn >= 2:
            y = y - (beta/oldb)*r1

        alfa = np.inner(v,y)
        y = y - (alfa/beta)*r2
        r1 = r2
        r2 = y
        y = psolve(r2)
        oldb = beta
        beta = np.inner(r2,y)
        if beta < 0:
            raise ValueError('non-symmetric matrix')
        beta = np.sqrt(beta)
        tnorm2 += alfa**2 + oldb**2 + beta**2 # unclear -----------------------------------------------

        if itn == 1:
            if beta/beta1 <= 10*eps:
                istop = -1  # Terminate later

        # Apply previous rotation Qk-1 to get
        #   [deltak epslnk+1] = [cs  sn][dbark    0   ]
        #   [gbar k dbar k+1]   [sn -cs][alfak betak+1].

        oldeps = epsln
        delta = cs * dbar + sn * alfa   # delta1 = 0         deltak
        gbar = sn * dbar - cs * alfa   # gbar 1 = alfa1     gbar k
        epsln = sn * beta     # epsln2 = 0         epslnk+1
        dbar = - cs * beta   # dbar 2 = beta2     dbar k+1

        # Compute the next plane rotation Qk

        gamma = np.linalg.norm([gbar, beta])       # gammak
        gamma = max(gamma, eps)
        cs = gbar / gamma             # ck
        sn = beta / gamma             # sk
        phi = cs * phibar              # phik
        phibar = sn * phibar              # phibark+1

        # Update  x.

        denom = 1.0/gamma
        w1 = w2
        w2 = w
        w = (v - oldeps*w1 - delta*w2) * denom
        x = x + phi*w
        
        # if solver == 'ipminres':
        # update xi
        
        w1v = w2v
        w2v = wv
        wv = (zv - oldeps*w1v - delta*w2v) * denom
        xi = xi + phi*wv             
        
        du = x[m:n_p]
        dz_a = zetaa - thetaa * du
        dz_b = zetab + thetab * du
        ds = np.concatenate((dz_a,dz_b))
        
        if itn > 1:
            sigma = max(1 - alpha_x, 1 - alpha_s)**3
            sigma = min(sigma, sigmamax)
            sigma = max(sigma, sigmamin)
            
            mu = sigma*mu0
        
        alpha_x, alpha_s = get_alpha(x_bar,s_bar,x[:n_p],ds,m,rho,u_a,u_b,c,Q,mu,A_pde,b_pde,alphatype=alphatype)
        
        xi_Q = xi[:n_p]      # n_p
        xi_adj = xi[n_p:2*n_p]  # n_p
        xi_x = xi[2*n_p:] # m
        z_a = s_bar[:m]
        z_b = s_bar[m:]
        dz = np.concatenate((np.zeros(m), dz_a - dz_b))
        
        p_inf = np.linalg.norm(-r_P + alpha_x*xi_x)
        d_inf = np.linalg.norm(-r_D + alpha_s*(xi_adj - dz) + alpha_x*xi_Q)
        mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m)

        # pinflist.append(p_inf)
        # dinflist.append(d_inf)
        # mulist.append(mu) # check the others as stopping criteria
        
        
        if (p_inf < tol_new*pinf0 and d_inf < tol_new*dinf0) or mu < mu0:
            # print('newnew stopping')
            break
        

        res = np.linalg.norm(b - A@x)
        if res < rtol*r0:
            break

        if istop == 0:
            if itn >= maxiter:
                istop = 6
        if istop != 0:
            break


    mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m)
    
    return postprocess(x), ds, p_inf, d_inf, mu, alpha_x, alpha_s, itn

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
            
            # print('av and av byproduct differ by', np.linalg.norm(av - avvv)/np.linalg.norm(av))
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
                   
        
        Ax += Axnew
        # Ax += y @ avs[:col+1, :]
        
        r = b - Ax
        
        # ------------------------------------------------------------------------------
        
        rnorm = np.linalg.norm(r)
        # print(rnorm)
        if (p_inf < tol_new*pinf0 and d_inf < tol_new*dinf0) or mu < mu0:
            # print('new stopping in iter',iteration+1, col+1)
            break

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

    # info = 0 if (rnorm <= atol) else maxiter
    
    # NEW -------------------------------------------------------------------------------
    mu = ((u + alpha_x*du - u_a).T @ (z_a + alpha_s*dz_a) + (u_b - (u + alpha_x*du)).T @ (z_b + alpha_s*dz_b))/(2*m)
    
    return x, ds, p_inf, d_inf, mu, alpha_x, alpha_s, itn

def update_SQP(f_hat_0,y_hat_0,y,v,y_,adj,bc,c_NL,funcspace):
    
    # update A
    afunc = Function(funcspace)
    afunc.vector()[:] = d_prime(y_,c_NL) # will only work for vector def
    a = inner(grad(y), grad(v))*dx + afunc*y*v*dx
    dummy = inner(Constant(0.0),v)*dx
    D, dummy1 = assemble_system(a, dummy, bc) # preserves symmetry
    # D = sp.csc_matrix(D.array())
    mat = as_backend_type(D).mat()
    D = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    
    # update b
    bfunc = Function(funcspace)
    bfunc.vector()[:] = -d(y_,c_NL) + d_prime(y_,c_NL)*y_
    f_hat = f_hat_0*v*dx + bfunc*v*dx
    mass = y*v*dx
    Mas, b = assemble_system(mass,f_hat,bc)

    # update Q
    qfunc = Function(funcspace)
    qfunc.vector()[:] = d_dblprime(y_,c_NL)*adj
    q11 = y*v*dx + qfunc*y*v*dx
    Q11 = assemble(q11)
    mat = as_backend_type(Q11).mat()
    Q11 = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    
    # q22 = beta*y*v*dx + d_fenics*y*v*dx
    # Q22 = assemble(q22)
    # Q22 = sp.csc_matrix(Q22.array())
    
    # update c
    cfunc = Function(funcspace)
    cfunc.vector()[:] = d_dblprime(y_,c_NL)*y_*adj
    y_hat = -y_hat_0*v*dx - cfunc*v*dx
    y_hat_dof = assemble(y_hat)
    
    # Q11, y_hat_dof = assemble_system(q11,y_hat,bc)
    
    # mat = as_backend_type(Q11).mat()
    # Q11 = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    
    c_y = y_hat_dof.get_local()
    c_u = np.zeros(adj.shape[0])
    # c_u = assemble_system(mass, -y_hat_0[1]*v*dx, bc)[1].get_local()
    c = np.concatenate((c_y,c_u))
    
    return D, Q11, b, c

# def prec_new(b,A1,A2,B1,B2): # sanity check, block triangular preconditioner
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

# def prec_new(b,A1,A2,B1,B2):
#     # B1 = B1hat
#     # A2 = A2hat
#     # print(np.linalg.norm(A1.toarray()+B2.toarray()))
    
#     m = A1.shape[0]
#     n = A2.shape[0]
#     b1 = b[:m]
#     b2 = b[m:n+m]
#     b3 = b[n+m:]
#     # print(np.linalg.inv(A1).shape,np.linalg.inv(A2).shape)
#     # g = spla.spsolve(A1+B1,b1-b3)
#     # x2 = spla.spsolve(A1+B1.T @ np.linalg.inv(-B2.toarray()) @ A2,-b1 + A1 @ g)
#     # x1 = g-x2
#     # x3 = spla.spsolve(-B2.T,A2 @ x2)
    
#     # return np.concatenate((x1,x2,x3))
#     mat = sp.bmat([[A1, None, B1.T],
#                    [None, A2, B2.T],
#                    [B1, A1-B1+B1.T@np.linalg.inv(B2.toarray().T)@A2, None]])
#     return spla.spsolve(mat,b)

def prec_new(b,A1,A2,B1,B2): # -M missing from constr
    # B1 = B1hat
    # A2 = A2hat
    
    m = A1.shape[0]
    n = A2.shape[0]
    b1 = b[:m]
    b2 = b[m:n+m]
    b3 = b[n+m:]
    
    y1 = spla.spsolve(B1,b3)
    y3 = spla.spsolve(B1.T,b1 - A1 @ y1)
    x2 = spla.spsolve(A2,b2 - B2.T @ y3)
    
    # ztilde = spla.spsolve(B1,B2 @ x2)
    # x1 = y1 - ztilde
    # zhat = spla.spsolve(B1.T,A1 @ ztilde)
    # x3 = b3 + zhat
    # x3 = y3
    
    # return np.concatenate((y1,x2,y3))
    mat = sp.bmat([[A1, None, B1.T],
                   [None, A2, B2.T],
                   [B1, None, None]])
    return spla.spsolve(mat,b)

# def prec_new(b,A1,A2,B1,B2):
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
    
#     ztilde = spla.spsolve(B1,B2 @ x2)
#     x1 = y1 - ztilde
#     # zhat = spla.spsolve(B1.T,A1 @ ztilde)
#     # x3 = b3 + zhat
#     x3 = y3
    
#     return np.concatenate((x1,x2,x3))

def prec_matching(y,Q11,M_tilde,Q22_diag,ml):
    m = Q11.shape[0]
    n = 2*m
    x = np.zeros(3*m)
            
    z = ml.solve(y[n:], tol = 0.0, maxiter = 5, cycle='V')
    # z = spla.spsolve(K + M_hat,y[n:]) # better with just diagonal
    z = Q11 @ z
    # x[n:] = spla.spsolve(K + M_hat,z) # better with just diagonal
    x[n:] = ml.solve(z, tol = 0.0, maxiter = 5, cycle='V')
    
    x[:m] = y[:m]/M_tilde
    x[m:n] = y[m:n]/Q22_diag
    return x

def IPM_SQP(dim_x,f_hat_0,y_hat_0,u_a,u_b,y_func,v_func,beta,Mass,Massu,bc,c_NL,funcspace,
            alphatype=None,tol=1e-8,maxiter=200,solver='ipminres',fix_tol=1e-10,
            tol_new=1e-3,inner_show=False,outer_show=False,tolmax=None,tol0=None,bmerit=0.0,restart=20):
    n = dim_x*2 #d_fenics.vector().get_local().shape[0]*2
    m = dim_x
    print('\n',m,'eq constraints,',n,'variables')

    x = np.ones(n)*1e-2
    # x = np.zeros(n)
    adj = np.zeros(m)
    s = np.ones(n)*1e+2
    z_vec = np.zeros(n)

    # Set fixed parameters, see below.
    sigma1 = 0.1
    sigmamin = 0.05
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
        z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))

        K, Q11, b, c = update_SQP(f_hat_0,y_hat_0,y_func,v_func,y,adj,bc,c_NL,funcspace)
        
        Q = sp.bmat([[Q11, None], [None, beta*Mass]])
        A = sp.hstack([K, -Massu])
        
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
        rhs = np.concatenate((-c - A.T @ adj - Q @ x + rhs_bnds, b - A @ x))

        # Construct K matrix
        Theta = sp.diags((z_ua/(u - u_a) + z_ub/(u_b - u)))
        D_bnds = sp.block_diag((sp.csc_matrix((m,m)),Theta))
        
        curlA = sp.csc_matrix(sp.bmat([ [Q + D_bnds, A.T], [A, None] ]))
        
        # construct preconditioner
        M_tilde = Q11.diagonal()
        Q22_diag = (beta*Mass + Theta).diagonal()
        M_hat = sp.diags(Mass.diagonal() / np.sqrt(Q22_diag) * np.sqrt(M_tilde))
        ml = pyamg.smoothed_aggregation_solver(sp.csr_matrix(K + M_hat))
        
        P_match = lambda y: prec_matching(y,Q11,M_tilde,Q22_diag,ml)
        P = spla.LinearOperator((3*m,3*m), P_match)
        # tim.tok()
        
        if tolmax and tol0 is not None:
            vartol = max(tolmax,mu/mu0*tol0)
            fix_tol = vartol
        
        if solver == 'ipminresI' or solver == 'ipgmres':
            
            r_P = -(A @ x - b)
            r_D = -(A.T @ adj - z_vec + c + Q @ x)
            r_mu = np.concatenate((mu - z_ua*(u - u_a),mu - z_ub*(u_b - u)))
            theta_inv = np.concatenate((z_ua/(u - u_a), z_ub/(u_b - u)))
            
            if solver == 'ipminresI':
                lhs, ds, p_inf, d_inf, mu1, alpha_x, alpha_s,itn = ipminresI(curlA,rhs, A,Q,Q11,beta*Mass,K,-Mass,Theta,b,theta_inv,r_P,r_D,r_mu,
                    x,s,rho,u_a,u_b,c,mu,sigmamin,sigmamax,tol_new,alphatype,M=P, rtol=fix_tol)
            else:
                Pnew = lambda y: prec_new(y,Q11,beta*Mass+Theta,K,-Mass)
                P = spla.LinearOperator((3*m,3*m), Pnew)
                # np.random.seed(0)
                # xx = np.random.rand(3*m)
                # print(np.linalg.norm((P @ xx - spla.spsolve(curlA,xx))[n:]))
                # break
                
                lhs, ds, p_inf, d_inf, mu1, alpha_x, alpha_s,itn = ipgmres(curlA,rhs, A,Q,Q11,beta*Mass,K,-Mass,Theta,b,theta_inv,r_P,r_D,r_mu,
                    x,s,rho,u_a,u_b,c,mu,sigmamin,sigmamax,tol_new,alphatype,M=P, rtol=fix_tol,restart=restart)
                print(np.linalg.norm(lhs))
                
            dxx = lhs[:n]
            dadj = lhs[n:] # dual step
                        
            # Make step
            x = x + alpha_x * dxx
            adj = adj + alpha_s * dadj
            s = s + alpha_s * ds

            # print(p_inf)
            # print(d_inf)
            xinf = p_inf
            sinf = d_inf
            mu = mu1
            
        else:
            if solver == 'minres':
                
                lhs, info = minres_custom(curlA,rhs,show=inner_show, rtol=fix_tol,M=P)
            elif solver == 'gmres':
                # counter
                iters = []
                def counter(residual):
                    iters.append(residual)
                    # print(residual)
                Pnew = lambda y: prec_new(y,Q11,beta*Mass+Theta,K,-Mass)
                P = spla.LinearOperator((3*m,3*m), Pnew)
                lhs, info = spla.gmres(curlA,rhs, callback=counter, callback_type='legacy',rtol=fix_tol,M=P,restart=restart)
                # print(np.linalg.norm(lhs))
                # lhs, info = spla.bicgstab(curlA,rhs, callback=counter,rtol=fix_tol,M=P,maxiter=500)
                info = len(iters)
            else:
                lhs = spla.spsolve(curlA, rhs)
                
            dxx = lhs[:n]
            dadj = lhs[n:] # dual step
            dz_ua = (-z_ua * dxx[m:] + mu)/(u - u_a) - z_ua
            dz_ub = (z_ub * dxx[m:] + mu)/(u_b - u) - z_ub
            ds = np.concatenate((dz_ua, dz_ub))

            alpha_x,alpha_s = get_alpha(x,s,dxx,ds,m,rho,u_a,u_b,c,Q,mu,A,b,bmerit=bmerit,alphatype=alphatype)
            # print(alpha_x,alpha_s)
            
            
            
            # condi = dxx[m:]/(u_b-x[m:]) > .5
            
            # dz_uaaff = -z_ua * dxx[m:]/(u - u_a) - z_ua
            # dz_ubaff = z_ub * dxx[m:]/(u_b - u) - z_ub
            # dsaff = np.concatenate((dz_uaaff, dz_ubaff))
            # alpha_xaff = 1.0
            # alpha_saff = get_alpha(x,s,dxx,dsaff,m,1.0,u_a,u_b,c,Q,0.0,A,b,alphatype=None)[1]
            
            # condition = ds/s > -.999
            # # print(condition.sum(), ds.shape[0])
            # xaff = x + alpha_xaff * dxx
            # saff = s + alpha_saff * dsaff
            # saff[condition] = (s + dsaff)[condition] # full step, u is a the bound so s just needs to be non-zero
            
            # uaff = xaff[m:]
            # z_uaaff = saff[:m]
            # z_ubaff = saff[m:]
            # muaff = ((uaff - u_a).T @ z_uaaff + (u_b - uaff).T @ z_ubaff)/n
            
            
                        
            # Make step
            x = x + alpha_x * dxx
            adj = adj + alpha_s * dadj
            s = s + alpha_s * ds
            
            u = x[m:]
            z_ua = s[:m]
            z_ub = s[m:]
            z_vec = np.concatenate((np.zeros(m), z_ua - z_ub))              
            
            xinf = np.linalg.norm(A @ x - b)
            sinf = np.linalg.norm(A.T @ adj - z_vec + c + Q @ x)
            mu = ((u - u_a).T @ z_ua + (u_b - u).T @ z_ub)/n
            
            itn = info
            
        iter_inner.append(itn)

        # Print the values
        if outer_show:
            print(f'{iter}\t{xinf:8.2e}\t{sinf:8.2e}\t{mu:8.2e}\t{itn}')
            # print(f'primal feasibility: {primal_feasibility:8.2e}')
            # print(f'dual feasibility: {dual_feasibility:8.2e}')
            # print(f'complementarity: {complementarity:8.2e}')
        
        
        # Check for termination. We have found a sufficiently accurate
        # solution if the relative primal residual, the relative dual
        # residual and the duality measure are all below tol.
        if (np.linalg.norm(xinf)/xinf0 < tol) and (np.linalg.norm(sinf)/sinf0 < tol) and (abs(mu) < tol):
            print('optimal solution found')
            break
        elif not np.linalg.norm(xinf) < 1e+1 or not np.linalg.norm(sinf) < 1e+1:
            print('ipm diverged in iteration', iter)
            break
        else:
            # Choose the centering parameter sigma. In the first iteration we
            # use the default value sigma1. In all later iterations we choose
            # sigma depending on the step lengths in the previous iteration.
            # sigma is the reduction in mu
            
            sigma = max(1 - alpha_x, 1 - alpha_s)**3
            # sigma = (muaff/mu)**3
            sigma = min(sigma, sigmamax)
            sigma = max(sigma, sigmamin)
            
            mu = sigma * mu
        
    tim.tok()
    # Print the values
    print(f'ipm iterations: {iter:4d}')
    print(f'primal feasibility: {xinf:8.2e}')
    print(f'dual feasibility: {sinf:8.2e}')
    print(f'complementarity: {mu:8.2e}')
    # if solver=='ipminres':
    print(f'avg, total inner iter: {int(np.round(np.mean(iter_inner),0))}, {np.sum(iter_inner)}')

    return x, adj, s, xinf, sinf, mu, iter, iter_inner

L = 1
alpha_bd = .5
beta = 1e-2
c_NL = 1/3

u_a = -alpha_bd
u_b = alpha_bd

# M + 1 points in each dimension, 2 dim
nc = np.array([5,6,7])
M_vec = 2**nc + 1
print(M_vec)

# vartol = min(1e-2,max(1e-5,1e-2*error))


e = np.zeros_like(M_vec,dtype=float)
e_fenics = np.zeros_like(M_vec,dtype=float)

for i, M in enumerate(M_vec):
    # space dimension
    dim_x = M**2
    print('M =', M, 'system size:', 3*dim_x)
    
    # b,c,Mmass,y_exact_func,coordinates,v2d,d2v,y_func,v_func,bc,y_soln_func,mesh,funcspace = get_mat_FEM_nonlin(M,L,alpha_bd,beta,c_NL)

    # Create mesh and define function space
    mesh = RectangleMesh(Point(-L,-L),Point(L,L),M-1,M-1)
    coordinates = mesh.coordinates()
    V = FunctionSpace(mesh, 'P', 1)
    v2d = vertex_to_dof_map(V)
    d2v = dof_to_vertex_map(V)
    # d_fenics = Function(V) # functions for updating etc.
    y_soln_func = Function(V)

    # Define variational problem
    y_func = TrialFunction(V)
    v_func = TestFunction(V)
    bc = DirichletBC(V, 0.0, DomainBoundary())    
    # assemble mass matrix
    mass = y_func*v_func*dx
    Mass = assemble(mass)
    # Mmass = sp.csr_matrix(Mass.array())
    mat = as_backend_type(Mass).mat()
    Mmass = sp.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size)
    
    dummy = inner(Constant(0.0),v_func)*dx
    matbc = as_backend_type(assemble_system(y_func*v_func*dx,dummy,bc)[0]).mat()
    Massbc = sp.csr_matrix(matbc.getValuesCSR()[::-1], shape=mat.size)
    
    Massu = Massbc.copy()
    boundary_dofs = list(bc.get_boundary_values().keys())
    Massu.setdiag(np.where(np.isin(np.arange(Massu.shape[0]), boundary_dofs), 0.0, Massu.diagonal()))
    Massu.eliminate_zeros()
    
    # exact soln
    V_elt = V.ufl_element()
    y_exact_func = Expression('1/(2*pi*pi)*sin(pi*x[0])*sin(pi*x[1])', element=V_elt)
    u_exact_func = Expression('fmax( fmin(sin(pi*x[0])*sin(pi*x[1]), alpha), -alpha)', element=V_elt, alpha=alpha_bd)
    phi_exact = Expression('beta*sin(pi*x[0])*sin(pi*x[1])', element=V_elt,beta=beta)
    
    y_exact_func = interpolate(y_exact_func, V)
    u_exact_func = interpolate(u_exact_func, V)
    phi_exact = interpolate(phi_exact, V)
    # rhs b
    b = 2*np.pi**2*y_exact_func + d(y_exact_func,c_NL) - u_exact_func
    # adj rhs
    yhat = 2*np.pi**2*phi_exact + d_prime(y_exact_func,c_NL)*phi_exact + y_exact_func
    # gradrhs = beta*u_exact_func - phi_exact
    
    # yhatc = [yhat,-gradrhs]
    
    x,adj,s,pinf,dinf,mu,ipm_iters,iter_inner = IPM_SQP(dim_x,b,yhat,u_a,u_b,y_func,v_func,beta,Mmass,Massu,bc,c_NL,V,
                                                        tol=1e-12,solver='exact',alphatype=None, #tolmax=1e-12,tol0=1e-4,
                                                        fix_tol=1e-6,tol_new=.3,inner_show=False,outer_show=True,restart=1000,maxiter=30)
    
    # tolmax=1e-10,tol0=1e-4
    print(np.linalg.norm(x))
    # compute L2 norm of global error
    # using fenics errornorm
    y_soln_func.vector()[:] = x[:dim_x]
    e_fenics[i] = errornorm(y_exact_func, y_soln_func)
    print('Fenics |e|_2 =' , e_fenics[i])

    # using numpy norm
    xx_vec = coordinates[:,0]
    yy_vec = coordinates[:,1]
    xx = xx_vec.reshape(M,M)
    yy = yy_vec.reshape(M,M)

    y_ipm_dof = x[:dim_x]

    y_exact = 1/(2*np.pi**2)*np.sin(np.pi*xx_vec)*np.sin(np.pi*yy_vec)
    y_exact_dof = y_exact[d2v]

    # Calculate the (global) error at each time step
    e[i] = np.sqrt((y_ipm_dof - y_exact_dof).T @ Mmass @ (y_ipm_dof - y_exact_dof))
    print('|e|_2 =' , e[i])
    
YY = x[:dim_x][v2d].reshape(M,M)
UU = x[dim_x:][v2d].reshape(M,M)
PP = adj[v2d].reshape(M,M)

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

plt.title("Error convergence, exact vs computed solution")
plt.loglog(1/M_vec, e_fenics, label="State var")
plt.loglog(1/M_vec,1/M_vec**2, label="O(1/M^2)", linestyle="--", color="black")
plt.xlabel("1/M")
plt.ylabel("Error")
plt.legend()
plt.show()