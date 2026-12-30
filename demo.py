import json
import math
from tinyjax import Value,grad
x=Value(.75);out=(x*x+2*x).tanh();graph=out.backward();errors=[]
for i in range(-50,51):
    point=i/20;h=1e-6
    expected=(math.tanh((point+h)**2+2*(point+h))-math.tanh((point-h)**2+2*(point-h)))/(2*h)
    errors.append(abs(grad(lambda v:(v*v+2*v).tanh(),point)-expected))
print(json.dumps({'function':'tanh(x*x + 2*x)','graph':graph,'finite_difference_points':101,'maximum_absolute_error':max(errors),'backend':'scalar Python CPU; no JIT or GPU'},indent=2))
