# Luna Tomato Advertising

**Autore:** Elmaze Murati · **Lënda:** Dizajni dhe Analiza e Algoritmeve · **Data:** 08/12/2026

Zgjidhje për sfidën **SpOC4 · Luna Tomato Advertising** (problemi *tie-breaker*) të ESA-s.
Detyra: një flotë anijesh rreth Hënës e errëson Hënën me ritëm të caktuar, që nga Toka të lexohet mesazhi Morse **„Tomatoes for sale"**. Qëllimi është ta bëjmë këtë me **sa më pak anije**.

| | |
|---|---|
| **Anije në zgjidhje** | **30** |
| **MSE** | 0.049815 (pragu është 0.05) |
| **Përbërja e flotës** | 23 Lyapunov · 4 Axial · 3 DRO |
| **Verifikim** | i përputhur me kodin zyrtar të ESA-s (`verify_official.py`): `objective=30, feasible=True` |
| **Provë me 29 anije** | gabimi më i mirë 139 mostra, pragu është 135, pra **jo e pranueshme** (shih [seksionin 8](#8--provat-me-29-anije)) |

---

##  Përmbajtja

1. [Problemi me fjalë të thjeshta](#1--problemi-me-fjalë-të-thjeshta)
2. [Si e zgjidh kodi](#2--si-e-zgjidh-kodi)
3. [Struktura e repo-s](#3--struktura-e-repo-s)
4. [Si ta ekzekutosh](#4--si-ta-ekzekutosh)
5. [Formati i zgjidhjes dhe dorëzimi](#5--formati-i-zgjidhjes-dhe-dorëzimi)
6. [Pamja 3D](#6--pamja-3d)
7. [Vërejtje të rëndësishme](#7--vërejtje-të-rëndësishme)
8. [Provat me 29 anije](#8--provat-me-29-anije)

---

## 1.  Problemi me fjalë të thjeshta

**Mesazhi.** Teksti ` Tomatoes for sale ` kthehet në kod Morse, pastaj në një sinjal binar prej **2710 mostrash** (`1` = Hëna errësohet, `0` = nuk errësohet). Pika, vija dhe pauzat kanë kohëzgjatje të përcaktuara, dhe i gjithë mesazhi zë rreth 0.9 të një periudhe sinodike (periudha e Hënës).

**Anijet.** Secila anije qarkullon në një orbitë periodike në sistemin Tokë–Hënë. Ka tri familje orbitash:

| Familja | Numri i orbitave në bazë | Kuti okultimi për periodë |
|---|---|---|
| **DRO** (Distant Retrograde Orbit) | 188 | 1 |
| **Lyapunov** | 291 | 2 |
| **Axial** | 300 | 2 |

**Kutia e okultimit.** Çdo herë që një anije „bie" në një moment të caktuar të orbitës së vet, ajo prodhon një kuti kohore me gjerësi **0.1036 ditë** (= 10 mostra). Sinjali i përbashkët i flotës është shuma e të gjitha kutive, e prerë në intervalin [0, 1], pra dy anije në të njëjtën kohë nuk e errësojnë Hënën më shumë.

**Pikëzimi.**

- Lejohet maksimumi **5 anije për orbitë**.
- Zgjidhja është e pranueshme kur MSE ≤ 0.05, pra kur nuk ka më shumë se **135 mostra të gabuara** nga 2710.
- Pikët janë numri i anijeve, dhe **më pak është më mirë**.

---

## 2.  Si e zgjidh kodi

Algoritmi punon në katër hapa. Ideja e vetme që e bën gjithçka të shpejtë është se baza e të dhënave ka tashmë frekuencat e okultimit, ndaj **nuk nevojitet integrim numerik** gjatë kërkimit.

1. **Greedy (fillimi).** Për secilën orbitë dhe fazë të mundshme llogaritet sa mostra të gabuara ndreq. Zgjidhet shtimi më i mirë, sa herë. Jep rreth **41 anije** me gabim 404.
2. **LNS (Large Neighbourhood Search).** Hiqen 1–3 anije dhe rifuten ato më të mirat nga një skanim i një nënbashkësie orbitash.
3. **Simulated Annealing (SA).** Pranohen herë pas here edhe ndryshime pak më të këqija (kriteri Metropolis), që kërkimi të mos ngecë në një minimum lokal. Versioni i shpejtë me `numba` bën rreth **1 milion lëvizje/sekondë** (versioni i parë LNS bënte ~5 lëvizje/sekondë).
4. **Shrink.** Kur zgjidhja është e pranueshme, hiqet anija që humb më pak (K → K−1) dhe LNS/SA riparon gabimin. Kjo përsëritet derisa nuk gjendet më zgjidhje e pranueshme.

---

## 3.  Struktura e repo-s

```
.
├── lta/                        # biblioteka kryesore
│   ├── problem.py              #   evaluatori (riimplementim i saktë i fitness zyrtar)
│   ├── solver.py               #   greedy, LNS dhe shrink
│   ├── fast_sa.py              #   pishina e kandidatëve + SA i shpejtë (numba)
│   ├── orbits.py               #   propagimi i orbitave CR3BP (scipy), për 3D
│   └── viewer_template.html    #   shablloni i skenës three.js
├── data/                       # bazat e orbitave të ESA-s
│   ├── db_dro.txt
│   ├── db_lyap.txt
│   └── db_axial.txt
├── results/                    # rezultatet
│   ├── solution.json           #   zgjidhja përfundimtare (për dorëzim)
│   ├── best_fleet.json         #   flota më e mirë: [orbita, faza] për secilën anije
│   └── lta_3d.html             #   faqja 3D e flotës
├── run_solver.py               # kërkimi LNS (greedy, LNS, shrink)
├── run_fast.py                 # SA i shpejtë për një K të caktuar
├── make_submission.py          # best_fleet.json  →  solution.json
├── verify_official.py          # provon zgjidhjen me kodin zyrtar të ESA-s
├── export_3d.py                # best_fleet.json  →  lta_3d.html
├── requirements.txt
└── README.md
```

> `lta_udp.py` (kodi zyrtar i ESA-s) **nuk është në repo**, sepse është material i ESA-s dhe nuk ripublikohet. Shkarkoje nga materialet zyrtare të sfidës, vendose në folderin kryesor të projektit (pranë `run_solver.py`) dhe përdore vetëm te `verify_official.py`. Skedari është te `.gitignore`.

---

## 4.  Si ta ekzekutosh

### Instalimi

```bash
pip install -r requirements.txt
```

Paketat: `numpy`, `scipy`, `matplotlib`, dhe `numba` (për SA-në e shpejtë).

### Komandat

| Çfarë dua të bëj | Komanda |
|---|---|
| Kërkim i plotë nga fillimi (LNS) | `python run_solver.py --time 1700 --per-k 45 --seed 1` |
| Vazhdim me seed tjetër | `python run_solver.py --start results/best_fleet.json --seed 7 --time 3000` |
| Provoj 29 anije me SA të shpejtë | `python run_fast.py --start results/best_fleet.json --k 29 --time 3000 --seed 3` |
| Krijoj skedarin e dorëzimit | `python make_submission.py` |
| Verifikoj me kodin zyrtar | `python verify_official.py results/solution.json lta_udp.py` |
| Gjeneroj faqen 3D | `python export_3d.py` |

Komanda e verifikimit supozon që `lta_udp.py` është në folderin kryesor. Nëse e ke diku tjetër, vendos rrugën e plotë në vend të `lta_udp.py`. Rezultati i pritur është:

```
OFFICIAL  objective=30  spacecraft=30  MSE=0.049815  feasible=True
```

**Detaje të vogla:**

- `run_solver.py` ruan flotën më të mirë te `results/best_fleet.json`.
- `run_fast.py` ruan `results/best_fleet_K29.json` **vetëm nëse** zgjidhja është e pranueshme (gabim ≤ 135).
- `export_3d.py` pranon edhe një flotë tjetër: `python export_3d.py results/best_fleet_K29.json`.
- `verify_official.py` e lexon `lta_udp.py` me kodim UTF-8, ndaj punon edhe në Windows.

---

## 5.  Formati i zgjidhjes dhe dorëzimi

**Vektori `x`** ka gjatësi **4674** (N + 5N, ku N = 188 + 291 + 300 = 779):

- Së pari numri i anijeve për secilën orbitë (0–5).
- Pastaj 5 faza për secilën orbitë, në intervalin [0, 2π).
- Rendi i orbitave: DRO, Lyapunov, Axial.

**Dorëzimi.** Faqja e sfidës është `spoc-4-luna-tomato-advertising`, problemi `tie-breaker`. Ngarko `results/solution.json` te faqja *Submit* e Optimize, ose me ndihmësin e ESA-s:

```python
from _submission_helper import create_submission
create_submission("spoc-4-luna-tomato-advertising", "tie-breaker", x, "solutions/my_submission.json")
```

ku `x` është fusha `x` e `results/solution.json`. Për këtë nevojitet llogaria jote te Optimize.

---

## 6.  Pamja 3D

`results/lta_3d.html` është një faqe interaktive me three.js që tregon flotën në kuadrin rrotullues Tokë–Hënë. Është një **ilustrim** i zgjidhjes, jo një kopje e saktë gjeometrike e mënyrës si pikëzohet (shih seksionin 7).

**Si ta hapësh.** GitHub e shfaq skedarin vetëm si kod. Shkarkoje (butoni ↓ pranë *Raw*) dhe hape me dy klikime në shfletues. Nevojitet internet, sepse three.js merret nga cloudflare.

**Çfarë tregon:**

| Element | Kuptimi |
|---|---|
| Orbita blu / portokalli / rozë | DRO / Lyapunov / Axial |
| Pikë e bardhë | anija në orbitë |
| **Pikë e kuqe** | kuti pikëzimi aktive (sipas formulës së konkursit) |
| **Halo e verdhë** | anija është fizikisht para Hënës, e parë nga Toka |
| Hëna e errët | errësim (sipas kutive ose gjeometrisë, zgjidhet nga lista) |

**Vija kohore** poshtë skenës ka tre rreshta: objektivi (gri), kutitë e pikëzimit (jeshile) dhe momentet kur flota është fizikisht para Hënës (e verdhë). Klikimi mbi të të çon në atë moment.

**Kontrollet:** rrotullim me miun, zoom me rrotën, *Pauzë/Luaj*, rrëshqitësi i kohës, shpejtësia (0.25×–3×), *Gjithë sistemi*, *Zoom te Hëna*, **Nga Toka** (kamera te Toka, Hëna si disk me anijet që kalojnë para saj), *Përmasa reale* dhe fshehja e orbitave.

**Rigjenerimi.** Faqja ndërtohet nga `lta/viewer_template.html` dhe `results/best_fleet.json`. Ekzekuto `python export_3d.py` pas çdo ndryshimi të flotës.

---

## 7.  Vërejtje të rëndësishme

**Kutia e dytë ndjek formulën zyrtare, jo gjeometrinë.**
Në evaluatorin zyrtar, kutia e dytë e Lyapunov dhe Axial përdor `(ph + π) / f`, ku radianët përzihen me kohë të pa-dimensionuar. Kjo ndryshon nga përshkrimi (okultim në π). Zgjidhja ndjek formulën zyrtare, sepse ajo përcakton pikët. Pasoja është se pozicioni i kutisë së dytë është shumë i ndjeshëm ndaj fazës, prandaj rrjeta e fazave është e hollë (16384 pika).

**Pse në 3D rreshti jeshil dhe ai i verdhë nuk përputhen plotësisht.**
Kutia e parë përputhet me gjeometrinë, sepse pika 0 e çdo orbite shtrihet mbi vijën Tokë–Hënë. Kutia e dytë vjen nga formula e frekuencave, jo nga pozicioni, ndaj shpesh bie kur anija është larg Hënës. Ky është një testim i thjeshtë mbi të dhënat, jo rezultat zyrtar. Animacioni e vendos anijen sipas kutisë së parë.

**Të dhënat.**
Bazat e orbitave `data/db_*.txt` vijnë nga materialet e sfidës së ESA-s (Optimize) dhe përdoren këtu vetëm për qëllime mësimore. `data/db_axial.txt` është pastruar nga teksti shtesë që kishte i përzier (kokë + 300 rreshta). `results/*.json` janë JSON të vlefshëm.

**Mjedisi.**
`lta/problem.py` funksionon pa `heyoka`, pa integrim numerik. `heyoka` nevojitet vetëm nëse përdor `lta_udp.py` zyrtar për vizatim ose propagim.

---

## 8.  Provat me 29 anije

Pas zgjidhjes me 30 anije provuam ta ulim flotën në 29. **Nuk u gjet zgjidhje e pranueshme.** Pragu është 135 mostra të gabuara.

| Mënyra | Gabimi më i mirë |
|---|---|
| SA nga zgjidhja me 30 anije (disa seed dhe temperatura) | 157–160 |
| SA nga flota fillestare me greedy me rastësi (nisje nga zero, 6 seed) | 139–162 |

Rezultati më i mirë ishte **139**, vetëm 4 mostra mbi pragun. Nisja nga zero hap zona që nuk arrihen nga zgjidhja me 30 anije, por rezultati varet shumë nga seed-i dhe nga koha. Provat u bënë me raunde disa minutëshe në një makinë me 1 bërthamë. Një kërkim më i gjatë (orë, disa seed paralelisht) mund ta arrijë 29, por nuk është garantuar. Prandaj zgjidhja e dorëzuar mbetet ajo me **30 anije**, e verifikuar me kodin zyrtar.
