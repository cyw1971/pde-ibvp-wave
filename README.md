# Leapfrog start-up, energy and phase for the 1D wave IBVP

Project 3 (PDE IBVP), Team 15 (solo). Chuyang Wang, 2363591.

Repository: https://github.com/cyw1971/pde-ibvp-wave

## Reproduce

```
python -m pip install -r requirements.txt
python code/validation_tests.py
python code/run_all.py
```

Pinned reproduction is `python code/run_all.py`. It writes `figures/*.png` and `figures/results.json`, and prints the centre-value and energy PASS lines used in the report.

## Layout

- `code/wave_schemes.py` — leapfrog (Taylor/copy + unequal last step) and Crank–Nicolson on `(u, u_t)`
- `code/diagnostics.py` — discrete \(L^2\), \(H^1_h\), staggered energy, last-zero phase, modal \(c_{\mathrm{num}}/c\)
- `code/run_all.py` — every table and figure
- `report/main.tex` — the report

Figures: Hovmöller field/residual (`fig01`), signed start-up error on two scales (`fig02`), refinement (`fig03`--`fig04`), energy/phase (`fig05`--`fig06`), CFL and cost (`fig07`--`fig08`), residual surface (`fig09`), dispersion (`fig10`), \(\nu\)-sweep (`fig11`), multi-mode (`fig12`).
