# Generating month list with Python locale

*Project conversation — last updated 2026-09-06*
*Source: https://claude.ai/chat/ced643c3-c455-49e4-8397-12a4c0ed394b*

---

**Human:**

python locale generate month list

---

**Assistant:**

To generate a list of localized month names in Python, you have a couple of good options.

## Using the `calendar` module (recommended)

The `calendar` module respects the current locale and is the cleanest way to do this:

```python
import calendar
import locale

# Set the locale (e.g. Brazilian Portuguese)
locale.setlocale(locale.LC_TIME, 'pt_BR.UTF-8')

# Full month names (index 0 is empty string, months are 1-12)
months = list(calendar.month_name)[1:]
print(months)
# ['janeiro', 'fevereiro', 'março', ...]

# Abbreviated month names
months_abbr = list(calendar.month_abbr)[1:]
print(months_abbr)
# ['jan', 'fev', 'mar', ...]
```

Note that `calendar.month_name` and `calendar.month_abbr` include an empty string at index 0, so you slice `[1:]` to get the 12 months.

## Using `locale.nl_langinfo` (Unix/Linux only)

```python
import locale

locale.setlocale(locale.LC_TIME, 'pt_BR.UTF-8')

months = [locale.nl_langinfo(getattr(locale, f'MON_{i}')) for i in range(1, 13)]
print(months)

months_abbr = [locale.nl_langinfo(getattr(locale, f'ABMON_{i}')) for i in range(1, 13)]
```

## Using `datetime.strftime`

```python
import locale
from datetime import date

locale.setlocale(locale.LC_TIME, 'pt_BR.UTF-8')

months = [date(2000, m, 1).strftime('%B') for m in range(1, 13)]
```

A few practical notes:

The locale string must be installed on your system. On Linux you may need `sudo locale-gen pt_BR.UTF-8` first. Common variants are `'pt_BR.UTF-8'`, `'pt_BR.utf8'`, or just `'pt_BR'`.

`locale.setlocale` is not thread-safe and changes state globally, so if you only need one language it can be cleaner to keep a hardcoded list. But for true localization, the `calendar` approach is best.

If you want capitalized names (locales often return lowercase), just apply `.capitalize()`:

```python
months = [m.capitalize() for m in list(calendar.month_name)[1:]]
```

Want me to show a version that gets month names for a specific locale without permanently changing the global locale state?

---

**Human:**

link for documentation of all distributions
rng = np.random.default_rng() modern_array = rng.standard_normal(size=(3, 4))

---

**Assistant:**

The modern NumPy random API (the `Generator` object you get from `np.random.default_rng()`) has all its distribution methods documented here:

**https://numpy.org/doc/stable/reference/random/generator.html**

That page lists every method available on the `Generator` object, including `standard_normal`, `normal`, `uniform`, `poisson`, `binomial`, `exponential`, `gamma`, `beta`, and the rest.

A couple of related pages you'll likely want:

The full list of distributions with their own detail pages (each with the PDF/PMF formulas and examples) is under the "Distributions" section: **https://numpy.org/doc/stable/reference/random/generator.html#distributions**

If you ever need to compare against the legacy `RandomState` API (the old `np.random.normal(...)` style), that's documented separately at **https://numpy.org/doc/stable/reference/random/legacy.html** — worth knowing about since a lot of older code and tutorials use it, but for new code the `default_rng()` approach you're using is the recommended one.

One note on your snippet: `standard_normal` gives you draws from N(0, 1). If you want to control the mean and standard deviation directly, use `rng.normal(loc=mu, scale=sigma, size=(3, 4))` instead — `standard_normal` only accepts `size` (and `dtype`/`out`), so there's no way to shift or scale it inline without doing `mu + sigma * rng.standard_normal(...)`.

---

**Human:**

```python
fig, ax = plt.subplots(facecolor="0.90", constrained_layout=False)
temperatura_12h = tempetatura[tempetatura.hour==12].temp.to_numpy()
n12 = len(temperatura_12h)
bins12 = 2*int(np.log2(n12))+1
temperatura_6h = tempetatura[tempetatura.hour==6].temp.to_numpy()
n6 = len(temperatura_6h)
bins6 = 2*int(np.log2(n6))+1
weigts12,edges12,p12 = ax.hist(temperatura_12h, bins=bins12, density=True, edgecolor="0.0", color="indianred", rwidth=2, alpha=0.5)
weigts6,edges6,p6 = ax.hist(temperatura_6h, bins=bins6, density=True, edgecolor="0.0", color="dodgerblue", rwidth=2, alpha=0.5)
ax.set_xlabel(r"Temperatura ($^\circ$C)")
ax.set_ylabel(r"Densidade de Probabilidade")
```

make this figure look fancy

---

**Assistant:**

Here's a polished version. The main upgrades: smooth KDE curves layered over the bars, mean markers, a clean legend, softened spines, and a light grid — plus a few fixes to your snippet (`rwidth=2` is invalid; it should be ≤ 1, and there were some typos).

> **Created file:** `temperatura_hist.py`

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.stats import gaussian_kde

# ----------------------------------------------------------------------
# Data prep (assuming `temperatura` is your DataFrame with .hour and .temp)
# ----------------------------------------------------------------------
temperatura_12h = temperatura[temperatura.hour == 12].temp.to_numpy()
temperatura_6h  = temperatura[temperatura.hour == 6].temp.to_numpy()

def sturges_like(x):
    """Your bin rule: 2*log2(n)+1 (a denser Sturges variant)."""
    return 2 * int(np.log2(len(x))) + 1

bins12 = sturges_like(temperatura_12h)
bins6  = sturges_like(temperatura_6h)

# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
})

C_12 = "#c1503f"   # deep warm red (noon)
C_6  = "#2f7ec4"   # deep cool blue (dawn)

fig, ax = plt.subplots(figsize=(8, 5), facecolor="white",
                       constrained_layout=True)
ax.set_facecolor("#fafafa")

# ----------------------------------------------------------------------
# Histograms (rwidth <= 1 !)
# ----------------------------------------------------------------------
hist_kw = dict(density=True, edgecolor="white", linewidth=0.8,
               rwidth=0.9, alpha=0.55)

w12, e12, _ = ax.hist(temperatura_12h, bins=bins12, color=C_12,
                      label=f"12 h  (n = {len(temperatura_12h)})", **hist_kw)
w6,  e6,  _ = ax.hist(temperatura_6h,  bins=bins6,  color=C_6,
                      label=f"6 h  (n = {len(temperatura_6h)})",  **hist_kw)

# ----------------------------------------------------------------------
# Smooth KDE curves on top
# ----------------------------------------------------------------------
xs = np.linspace(min(temperatura_6h.min(), temperatura_12h.min()),
                 max(temperatura_6h.max(), temperatura_12h.max()), 400)

for data, color in [(temperatura_12h, C_12), (temperatura_6h, C_6)]:
    kde = gaussian_kde(data)
    ax.plot(xs, kde(xs), color=color, lw=2.2)
    ax.fill_between(xs, kde(xs), color=color, alpha=0.08)

# ----------------------------------------------------------------------
# Mean markers
# ----------------------------------------------------------------------
for data, color in [(temperatura_12h, C_12), (temperatura_6h, C_6)]:
    m = data.mean()
    ax.axvline(m, color=color, ls=(0, (4, 3)), lw=1.4, alpha=0.9)
    ax.text(m, ax.get_ylim()[1]*0.97, f"  μ = {m:.1f}°",
            color=color, fontsize=9, va="top", ha="left", rotation=90)

# ----------------------------------------------------------------------
# Cosmetics
# ----------------------------------------------------------------------
ax.set_xlabel(r"Temperatura ($^\circ$C)")
ax.set_ylabel(r"Densidade de Probabilidade")
ax.set_title("Distribuição de Temperatura por Horário", pad=12)

ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())
ax.grid(True, which="major", color="0.85", lw=0.7)
ax.grid(True, which="minor", color="0.92", lw=0.5)
ax.set_axisbelow(True)

for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("0.4")

ax.legend(frameon=True, facecolor="white", edgecolor="0.85",
          framealpha=0.95, loc="upper right")

fig.savefig("temperatura_hist.png", dpi=200, bbox_inches="tight")
plt.show()
```

What changed and why:

The big fixes first. Your `rwidth=2` was invalid — `rwidth` is a fraction of the bin width, so it must be ≤ 1; I set it to `0.9` to get clean gaps between bars. The typos (`tempetatura`, `weigts`) are cleaned up too.

For the "fancy" part, the main additions are the smooth **KDE curves** drawn over each histogram, which make the shape of each distribution read instantly even where the bars are noisy. Each curve gets a faint fill underneath for depth. I also added dashed **mean lines** with rotated μ labels so the two populations are easy to compare at a glance, and a proper legend showing sample sizes.

The styling itself: white edges between bars instead of black (softer, more modern), a two-tier grid sitting behind the data, top and right spines removed, and a subtle off-white axes background against a white figure.

Two things worth flagging. Your bin rule `2*int(np.log2(n))+1` is a denser cousin of Sturges' rule — I kept it since you clearly chose it deliberately, but if the distributions look jagged you might try the Freedman–Diaconis rule (`bins='fd'`) which handles skew better. Also, I used `scipy.stats.gaussian_kde` for the curves; if you'd rather not depend on scipy, I can swap in a pure-NumPy KDE or drop the curves entirely.

Want me to add a rug plot along the x-axis, or turn this into a function that takes an arbitrary list of hours so you can compare more than two times of day?

---

**Human:**

perfect
now turn this into an exercice (markdown, variable temperature has been downloaded and studied before) just make the polished figure

---

**Assistant:**

> **Created file:** `exercicio_histograma_temperatura.md`

````markdown
# Exercise — Polished Temperature Distribution Figure

## Background

In the previous steps you downloaded and explored the `temperatura` dataset. You now have a `pandas.DataFrame` named `temperatura` in memory with (at least) these columns:

| column | meaning |
|--------|---------|
| `hour` | hour of the reading (integer, 0–23) |
| `temp` | measured temperature in °C |

No further data loading is required for this exercise — assume `temperatura` is already available.

## Objective

Produce **one polished figure** that compares the probability-density distribution of temperature at **06 h** and **12 h**.

The point of the exercise is not just to call `hist` twice, but to turn a rough plot into a publication-quality figure.

## Requirements

Your figure must:

1. Overlay the two histograms (06 h and 12 h) on the same axes, **density-normalized** (`density=True`).
2. Choose the number of bins **from the data** rather than hard-coding it. Use the rule
   $$k = 2\,\lfloor \log_2 n \rfloor + 1$$
   computed **separately** for each series (they may have different sample sizes).
3. Overlay a **smooth KDE curve** on top of each histogram so the shape is readable even where the bars are noisy.
4. Mark the **mean** of each series with a vertical line and label it.
5. Include a **legend** that reports the sample size `n` of each series.
6. Be visually clean: distinct warm/cool colors, transparency so both distributions stay visible where they overlap, a light grid *behind* the data, and top/right spines removed.
7. Label the axes: `Temperatura (°C)` on x, `Densidade de Probabilidade` on y, with a title.

## Hints

- `rwidth` in `ax.hist` is a *fraction* of the bin width — it must be `≤ 1`. A value around `0.9` gives clean gaps between bars.
- `scipy.stats.gaussian_kde` gives you the KDE in two lines; evaluate it on a dense `np.linspace` spanning both series.
- Set `ax.set_axisbelow(True)` so the grid does not sit on top of your bars.
- `alpha` in the range `0.5–0.6` keeps both histograms legible where they overlap.

## Deliverable

A single script (or notebook cell) that, given the existing `temperatura` DataFrame, generates and saves the figure as `temperatura_hist.png`.

---

<details>
<summary><strong>Solution</strong> (click to expand)</summary>

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.stats import gaussian_kde

# --- data prep -------------------------------------------------------
temperatura_12h = temperatura[temperatura.hour == 12].temp.to_numpy()
temperatura_6h  = temperatura[temperatura.hour == 6].temp.to_numpy()

def sturges_like(x):
    """Bin rule: 2*floor(log2(n)) + 1 (a denser Sturges variant)."""
    return 2 * int(np.log2(len(x))) + 1

bins12 = sturges_like(temperatura_12h)
bins6  = sturges_like(temperatura_6h)

# --- style -----------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
})

C_12 = "#c1503f"   # deep warm red (noon)
C_6  = "#2f7ec4"   # deep cool blue (dawn)

fig, ax = plt.subplots(figsize=(8, 5), facecolor="white",
                       constrained_layout=True)
ax.set_facecolor("#fafafa")

# --- histograms (rwidth <= 1 !) --------------------------------------
hist_kw = dict(density=True, edgecolor="white", linewidth=0.8,
               rwidth=0.9, alpha=0.55)

ax.hist(temperatura_12h, bins=bins12, color=C_12,
        label=f"12 h  (n = {len(temperatura_12h)})", **hist_kw)
ax.hist(temperatura_6h,  bins=bins6,  color=C_6,
        label=f"6 h  (n = {len(temperatura_6h)})",  **hist_kw)

# --- KDE curves ------------------------------------------------------
xs = np.linspace(min(temperatura_6h.min(), temperatura_12h.min()),
                 max(temperatura_6h.max(), temperatura_12h.max()), 400)

for data, color in [(temperatura_12h, C_12), (temperatura_6h, C_6)]:
    kde = gaussian_kde(data)
    ax.plot(xs, kde(xs), color=color, lw=2.2)
    ax.fill_between(xs, kde(xs), color=color, alpha=0.08)

# --- mean markers ----------------------------------------------------
for data, color in [(temperatura_12h, C_12), (temperatura_6h, C_6)]:
    m = data.mean()
    ax.axvline(m, color=color, ls=(0, (4, 3)), lw=1.4, alpha=0.9)
    ax.text(m, ax.get_ylim()[1]*0.97, f"  μ = {m:.1f}°",
            color=color, fontsize=9, va="top", ha="left", rotation=90)

# --- cosmetics -------------------------------------------------------
ax.set_xlabel(r"Temperatura ($^\circ$C)")
ax.set_ylabel(r"Densidade de Probabilidade")
ax.set_title("Distribuição de Temperatura por Horário", pad=12)

ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())
ax.grid(True, which="major", color="0.85", lw=0.7)
ax.grid(True, which="minor", color="0.92", lw=0.5)
ax.set_axisbelow(True)

for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("0.4")

ax.legend(frameon=True, facecolor="white", edgecolor="0.85",
          framealpha=0.95, loc="upper right")

fig.savefig("temperatura_hist.png", dpi=200, bbox_inches="tight")
plt.show()
```

</details>
````

Done. The exercise assumes `temperatura` is already loaded (as you specified), states the objective as producing the single polished figure, and lists the seven requirements that define "polished" — density normalization, the data-driven bin rule, KDE overlays, mean markers, the legend with sample sizes, clean styling, and axis labels. There are a few hints, and the full solution is tucked into a collapsible `<details>` block so a student can attempt it first.

Want me to also add a short "Discussion" prompt at the end (e.g. asking the student to interpret why the 6 h and 12 h distributions differ), or keep it purely as a plotting exercise?

---

**Human:**

smaller version, portuguese-BR

---

**Assistant:**

> **Created file:** `exercicio_histograma_temperatura_curto.md`

````markdown
# Exercício — Figura Polida de Distribuição de Temperatura

## Contexto

O `DataFrame` `temperatura` já foi baixado e estudado nas etapas anteriores. Ele contém as colunas `hour` (hora da medição, 0–23) e `temp` (temperatura em °C). Nenhum carregamento de dados adicional é necessário.

## Objetivo

Produza **uma única figura polida** comparando a densidade de probabilidade da temperatura às **06 h** e às **12 h**.

## Requisitos

1. Sobreponha os dois histogramas no mesmo eixo, normalizados (`density=True`).
2. Calcule o número de classes a partir dos dados, **separadamente** para cada série: $k = 2\lfloor \log_2 n \rfloor + 1$.
3. Sobreponha uma curva **KDE** suave em cada histograma.
4. Marque a **média** de cada série com uma linha vertical rotulada.
5. Inclua uma **legenda** informando o `n` de cada série.
6. Estilo limpo: cores quente/fria distintas, transparência na sobreposição, grade atrás dos dados, bordas superior e direita removidas.
7. Rótulos: `Temperatura (°C)` no eixo x, `Densidade de Probabilidade` no eixo y, com título.

## Entrega

Um script que gere e salve a figura como `temperatura_hist.png`.

---

<details>
<summary><strong>Solução</strong></summary>

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.stats import gaussian_kde

t12 = temperatura[temperatura.hour == 12].temp.to_numpy()
t6  = temperatura[temperatura.hour == 6].temp.to_numpy()

k = lambda x: 2 * int(np.log2(len(x))) + 1

C12, C6 = "#c1503f", "#2f7ec4"
fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
ax.set_facecolor("#fafafa")

hk = dict(density=True, edgecolor="white", linewidth=0.8, rwidth=0.9, alpha=0.55)
ax.hist(t12, bins=k(t12), color=C12, label=f"12 h  (n = {len(t12)})", **hk)
ax.hist(t6,  bins=k(t6),  color=C6,  label=f"6 h  (n = {len(t6)})",  **hk)

xs = np.linspace(min(t6.min(), t12.min()), max(t6.max(), t12.max()), 400)
for d, c in [(t12, C12), (t6, C6)]:
    ax.plot(xs, gaussian_kde(d)(xs), color=c, lw=2.2)
    ax.fill_between(xs, gaussian_kde(d)(xs), color=c, alpha=0.08)
    m = d.mean()
    ax.axvline(m, color=c, ls=(0, (4, 3)), lw=1.4)
    ax.text(m, ax.get_ylim()[1]*0.97, f"  μ = {m:.1f}°", color=c,
            fontsize=9, va="top", ha="left", rotation=90)

ax.set_xlabel(r"Temperatura ($^\circ$C)")
ax.set_ylabel(r"Densidade de Probabilidade")
ax.set_title("Distribuição de Temperatura por Horário", fontweight="bold", pad=12)
ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.grid(True, which="major", color="0.85", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="0.85", loc="upper right")

fig.savefig("temperatura_hist.png", dpi=200, bbox_inches="tight")
plt.show()
```

</details>
````

Pronto. Versão mais curta em português-BR: contexto enxuto, objetivo, os sete requisitos condensados e a solução compacta no bloco recolhível. O código da solução também foi encurtado (lambda para as classes, laço único para KDE e média) mantendo o mesmo resultado visual.
