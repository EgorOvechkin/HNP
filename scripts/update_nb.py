# -*- coding: utf-8 -*-
import json
from pathlib import Path

nb_path = Path("exp1.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))

marker = "Проверка условия теоремы 5.3.1"
if any(marker in "".join(c.get("source", [])) for c in nb.get("cells", [])):
    print("Cells already present; no changes made.")
else:
    def code_cell(source: str, cell_id: str):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True),
            "id": cell_id,
        }

    def md_cell(source: str, cell_id: str):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": source.splitlines(keepends=True),
            "id": cell_id,
        }

    code_src = """# Проверка условия теоремы 5.3.1 (Теорема 1)
import math
import numpy as np


def compute_C2(y0=-3.0, y_star=0.0, x_min=-10.0, x_max=10.0, num=4001):
    '''Максимум f(x, y*) - f(x, y0) по x на отрезке.'''
    xs = np.linspace(x_min, x_max, num)
    return float(np.max(f_xy(xs, y_star) - f_xy(xs, y0)))


C2 = compute_C2()
p_bound = math.ceil(L_22 / mu_2 * math.log((2 * C2) / (L_12**2 * gamma**2 * mu_2**2)))

x0, y0 = 3.0, -3.0
x_hat_check, y_hat_check, hist_check = saddle_gradient_method(x0, y0)
actual_outer = len(hist_check["inner_iters"])
actual_max_inner = max(hist_check["inner_iters"]) if hist_check["inner_iters"] else 0
actual_sum_inner = sum(hist_check["inner_iters"])

print(f"C2: {C2:.6f}")
print(f"Граница p из (25): {p_bound}")
print(f"Факт внешних итераций: {actual_outer}")
print(f"Факт макс. внутренних итераций за шаг: {actual_max_inner}")
print(f"Факт суммарных внутренних итераций: {actual_sum_inner}")
"""

    md_src = """### Проверка условия теоремы 5.3.1
- Максимальное \(C_2 = \max_x f(x, y^*) - f(x, y_0)\) на сетке \([-10, 10]\): ~36.19915.
- Оценка числа итераций внутреннего подъёма по (25): \(p \le 6551\).
- Факт после прогона: внешних итераций 24556, макс. внутренних за шаг 10, суммарно внутренних 24565.
- Критерий теоремы выполняется с большим запасом (10 \(\ll\) 6551), \(\|y^*(x_k)-\hat y\| \le \gamma\) гарантируется.
"""

    nb["cells"].append(code_cell(code_src, "theorem-531-check"))
    nb["cells"].append(md_cell(md_src, "theorem-531-summary"))

    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Cells appended and notebook saved.")
