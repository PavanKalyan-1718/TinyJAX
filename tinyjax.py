"""Educational scalar reverse-mode autodiff, not affiliated with JAX."""
import math
class Value:
    def __init__(self,data,parents=(),op='input'):
        self.data=float(data);self.grad=0.;self.parents=parents;self.op=op
    def __add__(self,other):
        other=wrap(other);return Value(self.data+other.data,((self,1.),(other,1.)),'add')
    __radd__=__add__
    def __mul__(self,other):
        other=wrap(other);return Value(self.data*other.data,((self,other.data),(other,self.data)),'mul')
    __rmul__=__mul__
    def tanh(self):
        result=math.tanh(self.data);return Value(result,((self,1-result*result),),'tanh')
    def backward(self):
        order=[];seen=set()
        def visit(v):
            if id(v) in seen:return
            seen.add(id(v))
            for parent,_ in v.parents:visit(parent)
            order.append(v)
        visit(self)
        for v in order:v.grad=0.
        self.grad=1.
        for v in reversed(order):
            for parent,local in v.parents:parent.grad+=v.grad*local
        return [{'op':v.op,'value':v.data,'gradient':v.grad} for v in order]
def wrap(x):return x if isinstance(x,Value) else Value(x)
def grad(fn,x):
    v=Value(x);out=fn(v);out.backward();return v.grad
