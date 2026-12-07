from pathlib import Path
import sys
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Vs, R, C, V0, t_end = 10.0, 1000.0, 1000e-6, 0.0, 5.0
tau = R*C
sizes = [0.2, 0.1, 0.05, 0.025]
root = Path(__file__).resolve().parent.parent

def f(t, vc):
    return (Vs-vc)/tau

def solve(h):
    n = round(t_end/h)
    assert math.isclose(n*h,t_end)
    t = np.linspace(0,t_end,n+1)
    euler = np.full(n+1,V0,dtype=float)
    rk4 = euler.copy()
    for i in range(n):
        euler[i+1] = euler[i]+h*f(t[i],euler[i])
        v = rk4[i]
        k1 = f(t[i],v)
        k2 = f(t[i]+h/2,v+h*k1/2)
        k3 = f(t[i]+h/2,v+h*k2/2)
        k4 = f(t[i]+h,v+h*k3)
        rk4[i+1] = v+h*(k1+2*k2+2*k3+k4)/6
    exact = Vs+(V0-Vs)*np.exp(-t/tau)
    return t,euler,rk4,exact

def main():
    print('RC charging: Vs=10 V, R=1000 ohm, C=0.001 F, V0=0 V, tau=1 s, final time=5 s')
    print('h(s) steps Euler(V) Euler error(V) RK4(V) RK4 error(V)')
    errors=[]
    for h in sizes:
        t,e,r,x=solve(h)
        a,b=abs(e[-1]-x[-1]),abs(r[-1]-x[-1])
        errors.append((a,b))
        print(f'{h:g} {len(t)-1} {e[-1]:.12f} {a:.8e} {r[-1]:.12f} {b:.8e}')
    print(f'Exact at 5 s: {x[-1]:.12f} V')
    for i in range(len(sizes)-1):
        a,b=np.array(errors[i])/errors[i+1]
        print(f'h {sizes[i]:g} -> {sizes[i+1]:g}: Euler ratio={a:.4f}, order={math.log2(a):.4f}; RK4 ratio={b:.4f}, order={math.log2(b):.4f}')
    t,e,r,x=solve(sizes[0])
    print(f'Maximum grid errors at h=0.2 s: Euler={max(abs(e-x)):.8f} V; RK4={max(abs(r-x)):.8f} V')
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}, Matplotlib {matplotlib.__version__}')
    (root/'figures').mkdir(exist_ok=True)
    plt.figure(); plt.plot(t,e,'o-',label='Euler'); plt.plot(t,r,'s--',label='RK4'); plt.plot(t,x,':',label='Exact'); plt.xlabel('Time (s)'); plt.ylabel('Capacitor voltage (V)'); plt.legend(); plt.tight_layout(); plt.savefig(root/'figures/rc_charging.png',dpi=160); plt.close()
    plt.figure(); plt.loglog(sizes,np.array(errors)[:,0],'o-',label='Euler'); plt.loglog(sizes,np.array(errors)[:,1],'s-',label='RK4'); plt.xlabel('Step size (s)'); plt.ylabel('Final absolute error (V)'); plt.legend(); plt.tight_layout(); plt.savefig(root/'figures/rc_error.png',dpi=160); plt.close()

if __name__ == '__main__':
    main()
