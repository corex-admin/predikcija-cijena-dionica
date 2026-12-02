**Zavrsni projekt: Strucnjak za umjetnu inteligenciju, AI centar Lipik**

**Predikcija cijena dionica primjenom strojnog učenja (ML)**

**Cilj:** Na temelju povijesnih dnevnih burzovnih podataka predvidjeti smjer promjene cijene do 
iduceg zatvaranja trgovanja, kao tri modelna signala: BUY, KEEP ili SELL.

**Projekt je edukacijska demonstracija, nije investicijski savjet ni automatizirano trgovanje.**
**Oznake nisu stvarne preporuke za kupnju/prodaju.**

**Instalacija:**

```bash
cd predikcija_cijena_dionica
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Pokretanje:**

#Prvi korak: preuzimanje podataka naredbom, potreban internet
python download_data.py

#Drugi korak: izrada modela, grafova i evaluacija naredbom
python train.py " + argument po zelji (opcionalno)

#Treci korak:** pokretanje lokalnog UX/UI (offline nakon gornja dva koraka)
python app.py

#Nakon 3 koraka projekt je posluzen lokalno na adresi: **http://127.0.0.1:5000/**

```bash
python download_data.py
python train.py                              # sve 4 dionice
python train.py --ticker GOOGL               # brzi test, samo 1 dionica
python train.py --ticker GOOGL --tune        # brzi test, samo 1 dionica s optimizacijom (CPU)
python train.py --model GradientBoosting     # prisilno odabran Gradient Boosting
python app.py                                # zadnji korak, pokretanje Flask backend-a

```
**Provjera bez stvarnih financijskih podataka**

```bash
python -m pytest -q
```
Testovi koriste iskljucivo umjetne podatke koji dokazuju da funkcije rade, nisu stvarni.

**Struktura**

```text
Predikcija_cijena_dionica/
├── PredikcijaCijenaDionica.ipynb            # objasnjeni Jupyter projekt (detaljna analiza)
├── download_data.py                         # skidanje podataka
├── train.py                                 # treniranje i evaluacija
├── app.py                                   # Flask lokalni web UI
├── market_ml/                               # osobni modul: features, evaluacija, konfiguracija
├── templates/index.html                     # korisnicko sucelje UX/UI
├── static/style.css                         # css za korisnicko sucelje
├── tests/test_project.py                    # automatske provjere s umjetnim podacima
├── requirements.txt                         # python instalacijski paketi potrebni za projekt
├── data/                                    # generira se: CSV (nije na GitHubu)
├── models/                                  # generira se: joblib (nije na GitHubu)
└── results/                                 # generiraju se: metrike i grafovi
```
**Reference**

- https://ranaroussi.github.io/yfinance/reference/index.html
- https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.BayesianRidge.html
- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
- Izvorne vjezbe s predavanja
