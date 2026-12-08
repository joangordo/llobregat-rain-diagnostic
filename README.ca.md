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

## Resultats (v2, 1 de desembre de 2026)

![Pic a temps de cada crescuda per braç a +6 h i +12 h](docs/figures/peak_on_time_v2.png)

20 crescudes del 2009–2024 (pics de 292 a 1.467 m³/s). 9 pluviòmetres de l'ACA contra 24
estacions XEMA (8 més van quedar fora per tenir menys del 85 % de dades des del 2009).

| mediana del pic a temps | persistència | LightGBM, 9 ACA | LightGBM, XEMA | oracle, 9 ACA | oracle, XEMA | GR4H sim., 9 ACA | GR4H sim., XEMA |
|---|---|---|---|---|---|---|---|
| +6 h | 0,54 | 0,44 | 0,59 | 0,68 | 0,70 | 0,25 | 0,29 |
| +12 h | 0,08 | 0,19 | 0,22 | 0,46 | 0,56 | 0,25 | 0,29 |

**Observació: sí, la xarxa XEMA ajuda, sobretot a +12 h.** Amb la mateixa pluja perfecta,
l'oracle amb la XEMA s'acosta més al pic en 19 de les 20 crescudes a +12 h (millora mitjana
del |log| de 0,124, interval del 95 % [0,052, 0,195], Wilcoxon p = 0,001). A +6 h les dues
xarxes empaten (0,020 [−0,111, 0,156]). Sense pluja futura, la XEMA també és millor als dos
horitzons. El guany és modest però molt constant; no es pot separar la densitat de la
cobertura (la XEMA també cobreix el Llobregat mitjà, on el model publicat no té cap
pluviòmetre de l'ACA).

**Estructura: no es pot respondre amb un GR4H agregat.** La simulació pura arriba, de mitjana,
a una quarta part dels pics a temps, unes 20 h tard. Amb el KGE, X3 queda al límit inferior
(5 mm) en els 10 calibratges i X4 s'allarga fins a 28–41 h: un sol dipòsit i un sol
hidrograma unitari no poden representar alhora les pujades ràpides de l'Anoia i del Baix
Llobregat, la resposta lenta de la capçalera i els embassaments. No és un error del codi: és
el límit d'un model agregat en aquesta conca.

**Què vol dir**

1. **La densitat de pluja és un límit, però petit.** Fins i tot amb pluja perfecta i la XEMA,
   el LightGBM arriba al 70 % del pic a temps a +6 h i al 56 % a +12 h. La major part del
   forat continua sense explicació.
2. **La pluja futura importa per arribar al pic a temps.** L'oracle guanya el mateix model
   sense pluja futura en el 75–90 % de les crescudes: la qualitat de la previsió de pluja
   continua sent la clau.
3. **Si el límit és l'estructura del model, continua obert.**

**Passos següents**

- Una variant des del 2009 amb les estacions XEMA a
  [llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
  (en temps real, la XEMA arriba per l'API del Meteocat).
- Respondre la pregunta d'estructura amb models sense el sostre dels arbres: la pluja de
  l'oracle (XEMA) als TCN i LSTM de `llobregat-model-benchmark`, avaluats amb el mateix pic a
  temps. Si tampoc passen del ~60 %, el límit no és l'estructura del LightGBM. Un GR4H
  semidistribuït (un per subconca, amb els aforaments aigües amunt com a entrades) és
  l'alternativa més física i més costosa.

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
| `persistence` | el cabal a *t* (referència) | cap |
| `aca9_past`, `xema_past` | LightGBM + Ridge (procediment de la referència) | observada fins al moment d'emissió *t* |
| `aca9_oracle`, `xema_oracle` | el mateix | + pluja observada a (*t*, *t* + *w*], *w* ≤ *h* |
| `gr4h_<xarxa>_sim` | GR4H, agregat, horari | pluja de conca observada fins al moment previst |
| `gr4h_<xarxa>_corrected` | GR4H × (obs/sim a *t*)^exp(−*h*/τ) | la mateixa, més el cabal observat a *t* |

El GR4H és la versió horària del GR4J (el `RunModel_GR4H` d'airGR), escrit en NumPy/Numba.
Simula la conca aigües avall de la Baells i de la Llosa del Cavall–Sant Ponç (uns 3.900 km²) i
hi suma els desembassaments observats. L'evapotranspiració potencial surt de la fórmula
d'Oudin amb una climatologia mensual de temperatura. Es calibra per evolució diferencial
sobre els anys d'entrenament de cada fold, amb el KGE com a objectiu (amb l'NSE, el calibratge
sacrifica els pics per ajustar els cabals baixos). La sortida `corrected` aplica la ràtio entre
l'observat i el simulat en el moment d'emissió i la deixa esvair amb l'horitzó; τ es tria per
a cada horitzó amb els anys d'entrenament.

**Crescudes i folds.** Una crescuda és un tram de cabal per sobre del llindar d'avís (el q99
del període); dos trams són la mateixa crescuda tret que el cabal passi 24 h per sota. Es
queden les 20 amb el pic més alt, i cadascuna s'avalua en una finestra de ±48 h al voltant del
pic, *segons el moment previst*. Els anys hidrològics amb crescudes es reparteixen en 5 grups
consecutius; les crescudes d'un grup les preveuen models entrenats amb tots els altres anys,
amb 7 dies de separació. Tots els braços s'avaluen exactament sobre les mateixes files.

**Mètrica.** Per crescuda, el **pic a temps**: la previsió més alta per als moments a ±2 h del
pic observat (cadascuna emesa *h* hores abans), dividida pel pic observat; la mètrica de
decisió n'és el |log|. Una previsió que copia el pic observat *h* hores tard hi surt malament,
com ha de ser. També es mostren el pic en qualsevol moment de la finestra, el desfasament del
pic, l'NSE i el RMSE. La persistència és la referència: un braç que no la supera en una
mètrica no diu res en aquella mètrica.

### Regla de decisió (pre-registrada per a la v2, abans d'executar-la)

Aparellant per crescuda, amb el pic a temps, als horitzons de decisió +6 h i +12 h, un braç candidat és **millor**
si l'interval bootstrap del 95 % (sobre les crescudes) de la millora mitjana exclou el zero,
**i** guanya almenys el 60 % de les crescudes, **i** a l'altre horitzó de decisió no és pitjor
de mitjana.

| pregunta | candidat | contra |
|---|---|---|
| observació | `xema_oracle` | `aca9_oracle` |
| estructura (9 ACA) | `gr4h_aca9_corrected` | `aca9_oracle` |
| estructura (XEMA) | `gr4h_xema_corrected` | `xema_oracle` |

Les preguntes d'estructura només es responen si la simulació pura del GR4H és creïble: la
mediana del seu pic a temps ha d'arribar a 0,5 als dos horitzons de decisió. Si no hi arriba,
la resposta és *no es pot respondre*: un GR4H que per si sol no reprodueix les crescudes no pot
dir si un model amb física ajudaria. El model és un límit si qualsevol de les dues preguntes
d'estructura surt que sí.

| observació | estructura | pas següent |
|---|---|---|
| sí | no | densificar la pluja (una variant des del 2009 amb la XEMA, radar) abans de canviar el model |
| no | sí | model híbrid: GR4H + LightGBM sobre el seu error |
| sí | sí | model híbrid alimentat amb la xarxa més densa |
| no | no | el límit és en un altre lloc: poques crescudes grans, la previsió de pluja mateixa, o la pregunta (una probabilitat calibrada de superar el llindar) |
| qualsevol | no es pot respondre | el GR4H agregat no ho pot dir: cal un model semidistribuït o un altre model conceptual |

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
hores en un portàtil; cada peça es desa en acabar, així que es pot aturar i reprendre. Cada
tipus de model (persistència, LightGBM, GR4H) té la seva pròpia empremta: si es canvia la
configuració del GR4H, només es torna a calcular el GR4H.

### Hold-out del model híbrid

El diagnòstic no llegeix mai el hold-out. El model híbrid (llobregat-hybrid-forecasting) fa
córrer el GR4H amb la pluja de la XEMA i també la necessita al seu hold-out, així que una
comanda l'escriu en un fitxer a part que el diagnòstic no llegeix:

```bash
# al projecte de referència: lectures fins al final del hold-out (els anys que ja hi ha al
# disc no s'actualitzen sense --overwrite)
uv run llobregat xema data --stations-file data/raw/xema/stations_candidates.csv --start 2024-01-01 --overwrite
# aquí
uv run llobregat-diag export-holdout --networks xema
```

Escriu `outputs/data/rain_xema_subbasins_with_holdout.parquet` amb els pluviòmetres de l'últim
`build`, comprova que la part d'abans del hold-out és la sèrie que va fer servir la validació
creuada, i s'atura si alguna subconca té menys del 85 % del hold-out.

## Sortides (`outputs/`)

| fitxer | contingut |
|---|---|
| `episodes.csv` | crescudes: pic, temps de pujada, any hidrològic, grup |
| `predictions.parquet` | cada braç, horitzó i fila de crescuda: emissió, moment previst, observat, previsió |
| `scores_by_flood.csv` | pic a temps, pic en qualsevol moment, desfasament, NSE i RMSE per braç, horitzó i crescuda |
| `comparisons.csv`, `answers.json` | comparacions aparellades i respostes a les preguntes |
| `summary.md` | tot plegat en una pàgina, amb els paràmetres del GR4H per grup |
| `figures/` | pic a temps per braç, i l'hidrograma de cada crescuda a +6 h |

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

## Lliçons de la primera tirada (v1, descartada)

Una primera tirada amb les dades reals es va descartar per dos errors de disseny, corregits a
la v2:

- **La mètrica no tenia en compte el temps.** La v1 comparava la previsió més alta en
  qualsevol moment d'una finestra de ±48 h amb el pic observat. Una previsió que copia el
  cabal observat arriba al pic correcte *h* hores tard i treia una puntuació perfecta: el
  GR4H amb la correcció de l'error "guanyava" així (retard mitjà del pic ≈ *h*, NSE de
  0,1–0,2). D'aquí ve el pic a temps i la referència de persistència.
- **El GR4H calibrat amb NSE no reproduïa les crescudes.** La simulació pura arribava a una
  quarta part dels pics, amb un NSE de calibratge de 0,5–0,66 i el paràmetre d'intercanvi X2
  al límit inferior (−3 mm/h) en gairebé tots els folds: un model agregat que no encaixa amb
  aquesta conca regulada. D'aquí ve el KGE, l'avís dels paràmetres al límit i la comprovació
  de validesa abans de respondre les preguntes d'estructura.

La v1 ja apuntava que la XEMA ajudava a +12 h i no a +6 h; la v2 ho ha confirmat amb la
mètrica correcta (vegeu Resultats).

## Dades i crèdits

Codi: MIT. Cabals, embassaments i pluviòmetres de l'ACA: [Agència Catalana de l'Aigua](https://aca.gencat.cat).
XEMA: [Servei Meteorològic de Catalunya](https://www.meteo.cat), portal de dades obertes de la
Generalitat de Catalunya. Es llegeixen a través del projecte de referència; no es
redistribueixen aquí. GR4H: Perrin, Michel i Andréassian (2003), *J. Hydrol.* 279; Mathevet
(2005), tesi doctoral; airGR (Coron et al., 2017). ETP: Oudin et al. (2005), *J. Hydrol.* 303.

No és un sistema oficial d'avisos. Per a informació oficial, consulteu l'ACA i Protecció Civil
de Catalunya.
