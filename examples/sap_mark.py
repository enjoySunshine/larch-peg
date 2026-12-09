import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

left = Tensor([0.1, 0.4, 0.0])
right = Tensor([0.3, 0.1, 0.2])
mark = Tensor([1.0, -1.0, 1.0])
short_l = Tensor([0.5, -0.2])
short_r = Tensor([0.1, 0.4])
short_y = Tensor([-1.0, 1.0])

show("原差", (left - right).sum())
show("原软", Tensor([0.2, -0.4]).softplus().sum())
attempt("间隙", lambda: left.margin_rank(right, mark, 0.2))
attempt("光滑", lambda: nn.PairwiseSoft()(left, right, mark))
attempt("反标", lambda: left.margin_rank(right, -mark, 0.2))
attempt("反滑", lambda: nn.PairwiseSoft()(left, right, -mark))
attempt("短隙", lambda: short_l.margin_rank(short_r, short_y, 0.2))
attempt("短滑", lambda: nn.PairwiseSoft()(short_l, short_r, short_y))

def graded(soft):
    a = Tensor([0.1, 0.4, 0.0])
    b = Tensor([0.3, 0.1, 0.2])
    y = Tensor([1.0, -1.0, 1.0])
    if soft:
        nn.PairwiseSoft()(a, b, y).backward()
    else:
        a.margin_rank(b, y, 0.2).backward()
    return a.grad

try:
    show("隙记", graded(False))
except Exception as exc:
    traceback.print_exc()
    print("隙记", type(exc).__name__, exc)
try:
    show("滑记", graded(True))
except Exception as exc:
    traceback.print_exc()
    print("滑记", type(exc).__name__, exc)
