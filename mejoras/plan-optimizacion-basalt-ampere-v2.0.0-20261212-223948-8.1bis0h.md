# 8.1bis0h — El prefill tilesado ya no es GPU-bound: el cuello de botella es el host

**Medido 2026-12-13 03:33–03:45, con el prompt de 3998 tokens reales (UltraChat, del corpus de
calidad) y la colocacion de expertos fijada con `--resident-budget-gib`, de modo que las dos builds
parten de los mismos expertos en RAM.**

## 8.1bis0h.1 — ABBA con la misma colocacion

`--resident-budget-gib 6` (3632 de los 11.00 GiB de expertos en RAM, 3029 en el SSD), el mismo prompt,
los mismos flags. En orden de corrida:

```
A baseline  24966.4 ms (160.1 tok/s)   host 1511.8 ms
B tilesada   3754.3 ms (1064.7 tok/s)  host 1628.3 ms
B tilesada   3769.1 ms (1060.5 tok/s)  host 1623.9 ms
A baseline  25112.1 ms (159.2 tok/s)   host 1511.7 ms
```

**6.7x de prefill** (la medicion anterior, con el camino del servidor y la colocacion automatica, dio
10.1x; la diferencia es el prompt y quien decide la colocacion, no el kernel).

## 8.1bis0h.2 — Los dos perfiles (nsys, `--trace=cuda`, mismo prompt y colocacion)

Tiempo total de kernels de GPU:

| | baseline | tilesada |
| --- | ---: | ---: |
| suma de los kernels de GPU | **23,97 s** | **2,32 s** |

**10,3x en la GPU.** Desglose:

| kernel | baseline | tilesada | por llamada |
| --- | ---: | ---: | ---: |
| `gr_up_mix_f8_ampere` | 16 095 ms (67 %) | 519 ms (21 %) | 201,2 -> 6,49 ms (**31,0x**) |
| `fp8_a8_gemm_ampere` | 6 225 ms (26 %) | 332 ms (13 %) | 77,8 -> 4,15 ms (**18,8x**) |
| `prompt_attn_kernel` | 433 ms | 443 ms | |
| `ada_gemm_kernel<1,1>` (fp4) | 396 ms | 401 ms | |
| `ada_gemm_kernel<0,0>` (fp4) | 197 ms | 201 ms | |
| `gemm_ada_kernel` (i8) | 214 ms | 214 ms | |
| `hc_read_kernel` | 72 ms | 75 ms | |
| resto | ~137 ms | ~95 ms | |

## 8.1bis0h.3 — El host ya no se solapa con la GPU

El tiempo del host trayendo expertos del SSD ("host H ms" en el log del prefill) es **aditivo** en las
dos builds:

```
baseline: 23,97 s (GPU) + 1,09 s (host) = 25,06 s   vs 24,70 s de pared
tilesada:  2,32 s (GPU) + 1,17 s (host) =  3,49 s   vs  3,45 s de pared
```

O sea: **el host espera ~1,1 s y la GPU no hace nada durante esa espera**. El prefill ya no es
GPU-bound; es GPU + host, sumados. El trabajo del host es un **piso fijo** de ~1,1 s que el kernel no
puede bajar.

## 8.1bis0h.4 — Donde queda el peso ahora

Del prefill tilesado de 3,45 s:

- 2,32 s (67 %) GPU, de los cuales **solo 851 ms son los dos kernels tilesados** (519 + 332); los otros
  1,47 s son atencion (443), los GEMM de fp4 (602) y el GEMM de i8 (214).
- 1,17 s (34 %) host.

Ademas, el siguiente cuello de botella ya no es un kernel: **la colocacion de los expertos**.

| expertos en el SSD | tiempo del host | prefill |
| ---: | ---: | ---: |
| 977 (1,6 GiB) | 831 ms | 3 119 ms |
| 1 041 (1,7 GiB) | 863 ms | 3 117 ms |
| 1 182 (1,9 GiB) | 1 325 ms | 3 653 ms |
| 3 029 (5,0 GiB) | 1 604 ms | 3 686 ms |

Bajar `--vram-reserve-mib` de 1024 a 256 deja sitio en VRAM para mas expertos y saca ~1000 expertos
del SSD: el host baja de 1 604 a 863 ms y el prefill de 3 686 a 3 117 ms (**-570 ms, -15 %**).

Cuidado: estas cuatro filas tienen cada una su propia colocacion, y la colocacion depende de la RAM
libre en el momento de arrancar el motor, que varia entre corridas (13,2-13,4 GiB libres). El ruido
entre corridas con la misma configuracion es de +-400 ms, del orden del efecto. Lo que si es solido es
la tendencia: menos expertos en el SSD, menos tiempo de host y prefill mas corto.

## 8.1bis0h.5 — Consecuencia para el plan

El tiling de F5 **ha hecho su trabajo**: 10,3x en la GPU, 6,7x en el prefill de pared. Seguir
optimizando los dos kernels tilesados tiene un techo de 851 ms (25 % del prefill), y el prompt ya no
es el problema.

Los siguientes objetivos, por orden de tamaño:

1. **La colocacion de los expertos** (host): ~1,1 s. Levers: `--vram-reserve-mib` mas bajo (medido:
   -570 ms), `--resident-budget-gib` mas alto (topado por el "RAM floor" de `--ram-reserve-mib` 2048),
   y un disco mas rapido.
2. **El GEMM de fp4** (602 ms, 17 %): no lo toca este cambio.
3. **La atencion del prompt** (443 ms, 13 %): no lo toca este cambio.

Y una nota sobre la suite: el `--smoke` del quality suite con 21 conversaciones dio KLD 0,0563 para la
build tilesada y 0,0551 para la baseline. El ABBA completo (417 conversaciones, 4 corridas) se lanzo y
se detuvo a la conversacion 60 de 410 de la primera: queda para otra sesion.

## 8.1bis0h.6 — `swappiness` (F6): cerrado, no hay que tocarlo

Medido con el motor corriendo:

- El motor **page-lockea** los expertos con el registro de CUDA, no con `mlock`: el log dice
  "resident 13.30 GiB, pinned 13.30 GiB; page-locked and mapped". Las paginas bloqueadas no se
  pueden intercambiar, asi que `swappiness` no las toca (el limite duro de `memlock` de esta maquina
  es 8 MiB y no afecta porque el registro no lo usa).
- El swap en uso (2,2 GiB) es de gnome-shell (141 MiB), VS Code, el Python de Hermes y otros procesos
  de escritorio: **el motor tiene 0 MiB en swap**.
- `vmstat` marca `si=0 so=0` de forma constante: no hay swap activo, el swap es residuo.

Bajar `swappiness` no cambiaria nada del motor y acercaria el OOM (30 GiB de RAM, 25 GiB ocupados).
**La levera correcta es la colocacion de los expertos, no `swappiness`.**
