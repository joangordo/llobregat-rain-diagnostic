# Què limita la previsió dels pics de crescuda del Llobregat: els pluviòmetres o el model?

[English](README.md)

Un experiment de diagnòstic petit per a la previsió de cabal del Llobregat a Sant Joan Despí. A
[llobregat-nwp-forecasting](https://github.com/joangordo/llobregat-nwp-forecasting), fins i tot
l'**oracle** (el model que rep la pluja futura *observada*, una previsió de pluja perfecta) es
quedava a la meitat o menys dels pics de les crescudes grans. Hi ha dues explicacions
possibles, i cadascuna porta a un pas següent diferent:

1. **Observació:** 9 pluviòmetres de l'ACA per a 4.900 km² no veuen bé la tempesta. Una xarxa
   més densa ajudaria.
2. **Estructura del model:** els arbres de *gradient boosting* no extrapolen per sobre del que
   han vist entrenant, sigui quina sigui la pluja. Un model amb física ajudaria.

Aquest repositori respon la pregunta sobre les **15–20 crescudes més grans** del 2009–2024, amb
tres comparacions:

- **Oracle amb XEMA contra oracle amb els 9 pluviòmetres de l'ACA.** Mateix model, mateixes
  files; només canvia la xarxa de pluja.
- **GR4H amb pluja observada contra l'oracle LightGBM.** Un model conceptual de
  pluja-escorrentia, amb la mateixa pluja, contra els arbres.
- **Sense pluja futura** (control): cada xarxa només amb la pluja coneguda en el moment
  d'emetre la previsió.

## Disseny

**Dades i període.** Les variables que no són pluja (cabal propi, aforaments aigües amunt,
embassaments, calendari), els paràmetres del LightGBM i el procediment d'ajust (LightGBM +
Ridge, selecció de fonts) són els del model publicat de
[llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
(variant `long`), llegits amb el seu propi codi. El període comença l'1 d'octubre del 2009,
perquè l'històric de la XEMA al portal de dades obertes comença el 2009. Acaba abans del
hold-out de la referència (octubre del 2024), que **no es llegeix mai**: la construcció de les
dades ho comprova i rebutja qualsevol fila a partir del seu primer dia.

**Xarxes de pluja.** `aca9` són els 9 pluviòmetres de l'ACA del model publicat. `xema` són totes
les estacions XEMA de la conca amb dades com a mínim en el 85 % del període (la regla de la
referència). Per comparar els 9 pluviòmetres amb una xarxa molt més densa en igualtat de
condicions, les variables de pluja són per subconca i per a tota la conca, mai per pluviòmetre.

**Braços.**

| braç | model | pluja |
|---|---|---|
| `aca9_past`, `xema_past` | LightGBM + Ridge (procediment de la referència) | observada fins al moment d'emissió *t* |
| `aca9_oracle`, `xema_oracle` | el mateix | + pluja observada a (*t*, *t* + *w*], *w* ≤ *h* |
| `gr4h_<xarxa>_sim` | GR4H, agregat, horari | pluja de conca observada fins al moment previst |
| `gr4h_<xarxa>_corrected` | GR4H × (obs/sim a *t*)^exp(−*h*/τ) | la mateixa, més el cabal observat a *t* |

El GR4H és la versió horària del GR4J (el `RunModel_GR4H` d'airGR), escrit en NumPy/Numba.
Simula la conca aigües avall de la Baells i de la Llosa del Cavall–Sant Ponç (uns 3.900 km²) i
hi suma els desembassaments observats. L'evapotranspiració potencial surt de la fórmula
d'Oudin amb una climatologia mensual de temperatura. Es calibra per evolució diferencial
sobre els anys d'entrenament de cada fold (NSE). La sortida `corrected` aplica la ràtio entre
l'observat i el simulat en el moment d'emissió i la deixa esvair amb l'horitzó; τ es tria per
a cada horitzó amb els anys d'entrenament.

**Crescudes i folds.** Una crescuda és un tram de cabal per sobre del llindar d'avís (el q99
del període); dos trams són la mateixa crescuda tret que el cabal passi 24 h per sota. Es
queden les 20 amb el pic més alt, i cadascuna s'avalua en una finestra de ±48 h al voltant del
pic, *segons el moment previst*. Els anys hidrològics amb crescudes es reparteixen en 5 grups
consecutius; les crescudes d'un grup les preveuen models entrenats amb tots els altres anys,
amb 7 dies de separació. Tots els braços s'avaluen exactament sobre les mateixes files.

**Mètrica.** Per crescuda: |log(pic previst / pic observat)|. També la ràtio del pic, el
desfasament del pic, l'NSE i el RMSE dins la finestra.

### Regla de decisió (pre-registrada, abans de cap resultat amb dades reals)

Aparellant per crescuda, als horitzons de decisió +6 h i +12 h, un braç candidat és **millor**
si l'interval bootstrap del 95 % (sobre les crescudes) de la millora mitjana exclou el zero,
**i** guanya almenys el 60 % de les crescudes, **i** a l'altre horitzó de decisió no és pitjor
de mitjana.

| pregunta | candidat | contra |
|---|---|---|
| observació | `xema_oracle` | `aca9_oracle` |
| estructura (9 ACA) | `gr4h_aca9_corrected` | `aca9_oracle` |
| estructura (XEMA) | `gr4h_xema_corrected` | `xema_oracle` |

El model és un límit si qualsevol de les dues preguntes d'estructura surt que sí.

| observació | estructura | pas següent |
|---|---|---|
| sí | no | densificar la pluja (una variant des del 2009 amb la XEMA, radar) abans de canviar el model |
| no | sí | model híbrid: GR4H + LightGBM sobre el seu error |
| sí | sí | model híbrid alimentat amb la xarxa més densa |
| no | no | el límit és en un altre lloc: poques crescudes grans, la previsió de pluja mateixa, o la pregunta (una probabilitat calibrada de superar el llindar) |

## Inici ràpid

```bash
uv sync
uv run pytest
uv run llobregat-diag demo     # tot el diagnòstic sobre una conca sintètica (~3 min)
```

Amb el projecte de referència al costat d'aquest, amb el dataset `long` i l'anàlisi de
variables construïts i l'històric de la XEMA descarregat (`uv run llobregat xema data`, que
també necessita la seva variant `full`):

```bash
uv run llobregat-diag build      # dades 2009-2024 de les dues xarxes (comprova el hold-out)
uv run llobregat-diag episodes   # revisa les crescudes i els grups abans de la tirada llarga
uv run llobregat-diag run        # es pot reprendre; --arms / --horizons per fer-ne una part
uv run llobregat-diag evaluate   # outputs/summary.md
uv run llobregat-diag figures
```

O bé `scripts/run_all.sh` (`scripts\run_all.bat` a Windows). La tirada ajusta 80 models
LightGBM (4 braços × 4 horitzons × 5 grups) i calibra el GR4H 10 vegades. Compta unes quantes
hores en un portàtil; cada peça es desa en acabar, així que es pot aturar i reprendre.

## Sortides (`outputs/`)

| fitxer | contingut |
|---|---|
| `episodes.csv` | crescudes: pic, temps de pujada, any hidrològic, grup |
| `predictions.parquet` | cada braç, horitzó i fila de crescuda: emissió, moment previst, observat, previsió |
| `scores_by_flood.csv` | ràtio del pic, desfasament, NSE i RMSE per braç, horitzó i crescuda |
| `comparisons.csv`, `answers.json` | comparacions aparellades i respostes a les preguntes |
| `summary.md` | tot plegat en una pàgina, amb els paràmetres del GR4H per grup |
| `figures/` | ràtio del pic per braç, i l'hidrograma de cada crescuda a +6 h |

## Limitacions (conegudes abans dels resultats)

- **15–20 crescudes són poques.** La regla demana un efecte clar i constant; un efecte petit
  sortirà com a "no".
- **Deixar grups fora, no validació operativa.** Els models també s'entrenen amb anys
  posteriors a la crescuda. Per comparar braços no és un problema (tots veuen els mateixos
  anys), però aquests resultats no són puntuacions operatives.
- **El GR4H és agregat.** Un sol dipòsit per a 3.900 km² amb un sol hidrograma unitari, i una
  àrea i una evapotranspiració aproximades. Si falla, un model semidistribuït encara podria
  funcionar; si funciona, la pregunta d'estructura queda resposta.
- **La XEMA no arriba en temps real a través de l'ACA.** Aquest experiment mesura què val la
  densitat, no si es pot operar (l'API del Meteocat la pot donar).
- **Només previsió puntual.**

## Dades i crèdits

Codi: MIT. Cabals, embassaments i pluviòmetres de l'ACA: [Agència Catalana de l'Aigua](https://aca.gencat.cat).
XEMA: [Servei Meteorològic de Catalunya](https://www.meteo.cat), portal de dades obertes de la
Generalitat de Catalunya. Es llegeixen a través del projecte de referència; no es
redistribueixen aquí. GR4H: Perrin, Michel i Andréassian (2003), *J. Hydrol.* 279; Mathevet
(2005), tesi doctoral; airGR (Coron et al., 2017). ETP: Oudin et al. (2005), *J. Hydrol.* 303.

No és un sistema oficial d'avisos. Per a informació oficial, consulteu l'ACA i Protecció Civil
de Catalunya.
