# Leapfrog start-up, energy and phase for the 1D wave IBVP

Project 3 (PDE IBVP), Team 15 (solo). Chuyang Wang, 2363591.

Repository: https://github.com/cyw1971/pde-ibvp-wave

Problem: `u_tt = u_xx` on (0,1), homogeneous Dirichlet data, `u(x,0) = sin(pi x)`, `u_t(x,0) = 0` (dimensionless; exact solution `sin(pi x) cos(pi t)`). Schemes: leapfrog with Taylor start-up, and Crank-Nicolson on `(u, u_t)`.

## Reproduce (one command)

```
python -m pip install -r requirements.txt
python code/reproduce.py          # unit tests, then every table and figure
```

Add `--pdf` to also rebuild `report/main.pdf` (needs `pdflatex`). Tested with Python 3.11.9, numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.2 (pinned in `requirements.txt`). The full run takes about a minute on a laptop.

The two steps can also be run separately:

```
python code/validation_tests.py   # 13 unit / manufactured-solution checks
python code/run_all.py            # writes figures/*.png and figures/results.json
```

`run_all.py` prints the centre-value and energy PASS lines quoted in the report; every number in the report tables comes from `figures/results.json`. Wall-clock cost numbers depend on the machine, the accuracy and operation counts do not.

## Layout

- `code/wave_schemes.py` - leapfrog (Taylor/copy start-up, unequal last step) and Crank-Nicolson on `(u, u_t)`
- `code/diagnostics.py` - discrete L2, H1_h seminorm, staggered and CN energies, last-zero phase lag, modal `c_num/c`
- `code/run_all.py` - every table and figure
- `code/validation_tests.py` - unit tests (exact-solution and energy checks)
- `code/reproduce.py` - one-command driver
- `report/main.tex` - the report; `chuyang_wang_project_3.pdf` is the compiled copy

Figures: Hovmoeller field/residual (`fig01`), signed start-up error on two scales (`fig02`), temporal and spatial refinement (`fig03`-`fig04`), energy and phase (`fig05`-`fig06`), CFL (`fig07`), matched-accuracy cost (`fig08`), residual surface (`fig09`), dispersion (`fig10`), nu-sweep (`fig11`), multi-mode (`fig12`).
