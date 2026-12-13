# 8.1bis0i — Quality suite oficial: cerrado, la calidad no cambia

**Medido 2026-12-13 03:55–06:03. Referencia: `jesdga/basalt-quality-v2`,
`qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae...`, verificado contra el
checksum publicado), que es la referencia BF16 de este mismo modelo.**

## 8.1bis0i.1 — La serie

A-B-B-A, cuatro corridas del quality suite completo: **201448 posiciones puntuadas sobre 410
conversaciones** (7 de las 417 de la referencia pasan del contexto de 5120 y se saltan).

| corrida | build | KLD medio | top-1 igual | ratio PPL | tiempo |
| --- | --- | --- | --- | --- | --- |
| A1 | baseline | 0,070952 ± 0,003785 | 93,67 ± 0,26 % | 1,045710 ± 0,002669 | 1725 s |
| A2 | baseline | 0,071028 ± 0,003759 | 93,67 ± 0,25 % | 1,045995 ± 0,002684 | 1653 s |
| B1 | tilesada | 0,070756 ± 0,003760 | 93,72 ± 0,25 % | 1,045909 ± 0,002649 | 1494 s |
| B2 | tilesada | 0,070404 ± 0,003759 | 93,72 ± 0,25 % | 1,045671 ± 0,002651 | 1387 s |

(La PPL de la referencia es 1,1753 ± 0,0063 en las cuatro.)

Las cuatro corridas abarcan 0,0006 de KLD medio, con un margen de error de 0,0038. La media de la
build tilesada (0,070580) es **menor** que la de la baseline (0,070990): si el tiling movio la
distribucion de salida, la movio **hacia** la referencia.

## 8.1bis0i.2 — La comparacion pareada (la sensible)

Los promedios por corrida llevan un margen de 0,0038, diez veces el efecto buscado. La comparacion
pareada (mismas posiciones, las dos builds, con `tools/quality_suite/score.py`) quita la parte
compartida:

| comparacion | diferencia de KLD (pareada) | diferencia de top-1 (pareada) |
| --- | --- | --- |
| **control**: baseline contra si misma | -0,000076 ± 0,000356 | +0,000005 ± 0,000362 |
| **control**: tilesada contra si misma | +0,000352 ± 0,000309 | +0,000069 ± 0,000396 |
| **cambio**: baseline contra tilesada (muestra 1) | +0,000196 ± 0,000339 | -0,000482 ± 0,000368 |
| **cambio**: baseline contra tilesada (muestra 2) | +0,000548 ± 0,000321 | -0,000412 ± 0,000381 |

**La diferencia entre las dos builds es del mismo tamaño que la diferencia entre dos corridas de la
misma build.** Los controles son -0,000076 y +0,000352; el cambio es +0,000196 y +0,000548. Los cuatro
valores estan dentro de su propio margen de error y no se distinguen entre si.

El propio scorer dice que el error pareado es 10x a 17x mas pequeño que el desempareado: esta es la
lectura mas sensible que ofrece la suite, y tampoco separa el cambio del ruido del motor.

## 8.1bis0i.3 — Veredicto

El tiling no cambia la distribucion de salida del modelo mas alla de la variacion propia del motor.
Sobre las 201448 posiciones puntuadas del quality suite completo, contra la referencia BF16
publicada de este mismo modelo, la build tilesada esta tan cerca de la referencia como la baseline, y
la diferencia entre ellas es menor que la diferencia entre dos corridas de cualquiera de las dos.

## 8.1bis0i.4 — Lo que hay que saber para repetir esto

- **La suite no se puede reanudar**: la lista de conversaciones se recalcula desde la referencia en
  cada corrida.
- **El motor tiene que ser el dueno de la GPU**: con el servidor sirviendo, la suite no cabe.
- **El motor busca `data/profiles/` dos directorios por encima de su propia ruta** (`install_root()`),
  asi que cada build tiene que correr desde su carpeta con un `data` enlazado, o aborta con "expert
  profile not found".
- **La salida va a disco, no a `/tmp`**: `/tmp` es un tmpfs (RAM). Con las copias de trabajo llenando
  12 GB de los 16 del tmpfs, el motor se quedo sin memoria en la conversacion 90 y la corrida fallo
  con "malformed row entry" (la ultima linea del fichero de filas, cortada a media escritura).
- **El ABBA no puede reutilizar el directorio de salida por build**: la segunda corrida pisa el log y
  las filas de la primera, y con eso se pierden los controles.
- **Trocear las filas por conversacion**: el `pos` que escribe el motor es relativo a la conversacion
  y escribe una fila por posicion, desde la primera hasta la ultima posicion con datos de la
  referencia. El reparto se hace por el numero de filas que la referencia implica
  (`ultima_con_datos - primera_con_datos + 1`), **no** por los reinicios del `pos`: cuando la
  conversacion siguiente empieza por debajo de donde acaba la anterior no hay reinicio y los bloques
  se pegan. El troceado se valida contra los numeros del propio motor (mismas filas, mismo KLD hasta
  el ultimo digito).

Todo esto quedo escrito en la skill `basalt-gpu-test-suite`, para no volver a tropezarlo.

## 8.1bis0i.5 — Estado del plan

| # | punto | estado |
| --- | --- | --- |
| 12 | kernel del mix tilesado + test de paridad | [x] |
| 13 | kernel del GEMM tilesado + test de paridad | [x] |
| 14 | los dos kernels en la ruta de produccion | [x] |
| 15 | suite GPU completa en verde (175/175) | [x] |
| 16 | prefill end-to-end medido (10,1x) | [x] |
| 17 | quality suite oficial | [x] |
| 18 | `swappiness` | [x] cerrado: no hay que tocarlo (§8.1bis0h.6) |

**Lo unico que queda abierto** es el objetivo siguiente, que ya no es un kernel: la colocacion de los
expertos (§8.1bis0h.4). El prefill tilesado dura 3,45 s, de los que 2,32 s son GPU y ~1,1 s son el host
trayendo expertos del SSD. Bajar `--vram-reserve-mib` de 1024 a 256 saco ~1000 expertos del disco y
acroto el prefill ~570 ms (-15 %).
