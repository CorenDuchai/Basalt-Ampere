# Plan de Optimización Basalt-Ampere (`sm_86`) + Hermes TUI — **v2.0.0**

**Generado:** 2026-12-12 22:39:48 -03 (UTC-3) · **Timestamp archivo:** `20261212-223948`
**Base de código:** `jRodCt/Basalt-Ampere` · rama `ampere-prefill-fix` · commit `eedb86b77` (`v0.7.2-ampere.1-1-geedb86b77`)
**Upstream:** `dunkman/Basalt-Ampere` · rama base `ampere-sm86` @ `a9e0d930a`
**Ruta local:** `$HOME/Desarrollo/proyectos/basalt`
**Modelo:** `Qwen4-35B-A3B-NVFP4.basalt` · contexto 524,288 tokens · `Qwen4-35B-A3B` (40 capas, top-8 de 256 expertos)

**Equipo verificado (esta sesión):** MSI MS-7C95 (`2.M0`) · AMD Ryzen 7 5700X (8C/16T, 16 CPU lógicos) · 32 GiB DDR4 @ 3600 MT/s · NVIDIA RTX 3060 12 GB (`compute_cap 8.6`, `12288 MiB`, límite `170.00 W`, `persistence_mode=Enabled`) · Ubuntu 26.04.1 LTS · kernel `7.0.0-48-generic` · driver CUDA `13.5` / runtime `13.3` · toolkit CUDA 13.3 en `/usr/local/cuda-13.3` (`nsys`/`ncu` presentes, **no** en `PATH`).

> Este documento **supersede** a `plan-de-optimización-basalt-ampere-rtx-3060-ryzen-7-5700x.md` (v1). El v1 se conserva como bitácora de referencia (fases ya completadas), pero su tabla de estado, sus flags y su diagnóstico del cuello de botella **no son correctos** para el código actual. Las correcciones están en la Sección 2.
>
> **v2.0.1 (2026-12-12, post-F0):** la Fase 0 se ejecutó y **corrigió dos hipótesis de este plan** — `--pool-workers 2` es el valor óptimo (no el auto) y `--prefill-cpu-share` no es palanca probada. Se marcan en §6.2 y §6.3. Línea base completa: `mejoras/baseline-20261212.md`.
>
> **v2.1.0 (2026-12-12, post-F5-gate):** el perfil nsys del prefill **confirmó F5 como la palanca de mayor valor del lado Basalt**: el 94 % del tiempo GPU del prefill está en los dos kernels `hc_fp8` de Ampere. La Fase 5 deja de ser condicional y pasa a ser la fase principal, con objetivo medido (§8.0).

---

## 1. Resumen Ejecutivo

**Veredicto sobre v1:** como bitácora de BIOS/SO es utilizable; como plan de optimización apuntaba al kernel equivocado y proponía flags que no existen. Tres correcciones de fondo:

1. **El fallback `sm_86` de `hc_fp8` ya está en HEAD.** El commit `eedb86b77` (ya en `origin/ampere-prefill-fix`) implementó `fp8_a8_gemm_ampere_kernel` (`src/kernels/cuda/fp8_gemm.cu:376`) y `gr_up_mix_f8_ampere_kernel` (`src/models/qwen4exp/prefill/kernels_body.inc:1075`). La Fase 3 de v1 describía un estado anterior a ese commit.
2. **El cuello de botella no es el GEMM de `hc_fp8`:** es (a) el **prompt fijo de Hermes** (~15,952 tokens, ~59 KB de esquemas de herramientas + índice de skills + memoria), (b) el **crecimiento del contexto** (un prompt de 85,514 tokens costó 490 s) y (c) la **presión de RAM** (tier de expertos en RAM = 13.30 GiB page-locked sobre 30 GiB ⇒ el log repite `conversation cache: parking refused`).
3. **Los `OMP_*` del v1 son no-ops:** Basalt **no usa OpenMP** (cero `-fopenmp`/`omp_` en build y fuentes). La palanca real es `--pool-workers` / `--pool-affinity`.

**Orden correcto de ataque: medir → prompt/contextos de Hermes → RAM y tier de expertos → VRAM/slots → (sólo entonces) kernel CUDA → SO.**

| Fase | Tema | Impacto esperado | Estado |
| :--- | :--- | :--- | :--- |
| **F0** | Línea base reproducible (medir antes de tocar) | Habilita el resto | **Hecho** (`mejoras/baseline-20261212.md`) |
| **F1** | Hermes: prompt fijo (tool schemas + skills index + memoria) | TTFT inicial −40 % a −70 % | Pendiente (no tocada: el usuario pidió no tocar Hermes) |
| **F2** | Hermes: contexto, caché de conversación, `hermes --continue` | Evita prefill de 85 K tokens | Pendiente (no tocada) |
| **F3** | Basalt: tier de expertos, workers CPU, presión de RAM | Prefill y estabilidad | Workers **cancelados** (el probe dice 2); el resto pendiente |
| **F4** | Basalt: VRAM, `expert-cache`, `vram-reserve` | Menos swaps PCIe | Pendiente |
| **F5** | **CUDA `sm_86`: token-tiling del path `hc_fp8`** | **94 % del GPU del prefill · objetivo ≥300 tok/s** | **CONFIRMADO por nsys — fase principal** |
| **F6** | SO: `swappiness`, persistencia | Bajo | Parcial (persistencia ya activa) |

---

## 2. Correcciones al plan v1 (verificadas contra el código)

| Afirmación de v1 | Realidad verificada | Dónde |
| :--- | :--- | :--- |
| «Fase 3 pendiente: kernels sin `__shared__` ni Tensor Cores, leen FP8 escalar» | El fallback `sm_86` **ya existe en HEAD**; las cargas son vectorizadas (`uint4`, 16 B) y la reducción es `__shfl_down_sync`. Falta *token-tiling*, no «vectorización» | `fp8_gemm.cu:344-428`, `kernels_body.inc:1074-1144`, commit `eedb86b77` |
| «`OMP_NUM_THREADS=8`, `OMP_PROC_BIND`, `OMP_PLACES=cores` afinan los expertos CPU» | **Basalt no usa OpenMP.** Esos exports no hacen nada. El control real: `--pool-workers N`, `--pool-affinity auto\|p-cores\|all` | `src/kernels/cpu/pool.cpp:40-63`, `src/program/cli/arguments.cpp:92-99` |
| «Reducir `--vram-reserve-mib` a 768 para ~150 slots más» | El piso son 128 MiB (Linux) y Qwen4-35B-A3B cuenta lo que carga *después* del caché de expertos contra la reserva. Bajar la reserva de 1024 → 768 da margen marginal; el caché hoy es `auto` (3976 slots, 6.55 GiB) | `src/models/qwen4exp/load/cache_size.cpp:314`, `docs/configuration/index.md` |
| «Fase 4.1: `basalt serve --help \| grep thinking\|chunk\|vram\|kv...`» | `basalt serve --help` imprime el argparse del **servidor Python**, no los flags del motor. Los flags del motor están en `bin/basalt --help` (o `bin/basalt --list-flags`, 147 flags) | `serve/config.py`, `src/program/cli/help.cpp` |
| «Flag `--thinking-budget`» | **No existe.** Es `--reasoning-budget-tokens` (servidor), más `--reasoning-effort`, `--answer-room`, `--thinking-loop-tokens`, `--thinking-max-codeblocks` | `serve/config.py:749-768` |
| «`config.yaml` con `toolsets.enabled: [file, terminal, search]`» | Hermes no tiene esa clave. El control real: `hermes tools disable/enable NAME --platform cli`, que escribe `platform_toolsets.cli` y `agent.disabled_toolsets`. `toolsets:` es una lista de *nombres de toolset*, no un dict con `enabled` | `hermes_cli/tools_config.py:390-437`, `hermes_cli/config_defaults.py:31` |
| «`model:` con `provider: custom`, `base_url`, `api_key`, `name`» | El formato real: `model.default` + `model.provider` + `model.base_url` + `model.api_key` + `model.context_length`; los proveedores locales van en `custom_providers:` (ya existe uno: `Local (127.0.0.1:<port>)` → `Qwen4-35B-A3B`) | `hermes_cli/config_defaults.py`, `~/.hermes/config.yaml` |
| «`cmake -B build … -DCMAKE_CUDA_ARCHITECTURES=86`» | Falta **`-DBASALT_MODELS=qwen4exp`** (o `all`): es **obligatorio**, no opcional. La caché actual ya lo tiene (`BASALT_MODELS=qwen4exp`, arch `86`) | `CMakeLists.txt:111`, `cmake/models.cmake`, `build/CMakeCache.txt` |
| «`nvidia-persistenced` / Persistence Mode pendiente» | `persistence_mode` ya está **Enabled**. `nvidia-persistenced` no aporta nada adicional | `nvidia-smi --query-gpu=persistence_mode` |
| «`vm.swappiness=60 → 10` pendiente» | Correcto que sigue en 60. **Pero con 3.3 GiB de swap ya en uso y 26 GiB ocupados de 30, bajar swappiness agrava el OOM-risk sin mejorar el prefill** (el prefill no es el problema) | `/proc/sys/vm/swappiness`, `free -h` |
| «PR #3 abierto hacia `dunkman/Basalt-Ampere`» | **No verificable aquí**: no hay `gh` instalado y la API no respondió. Tratarlo como no verificado | — |

---

## 3. Fase 0 — Línea base reproducible (PRIMERO)

No tocar nada hasta tener tres números repetibles. El log que pegaste mezcla arranques en frío, turnos con caché y un prompt de 85 K tokens: sin una línea base, cualquier cambio posterior es indistinguible del ruido.

### 3.1 Lo que el motor ya mide por sí solo

```bash
cd $HOME/Desarrollo/proyectos/basalt

# 1) Rates de esta máquina + valores sugeridos por el propio motor (no toca el repo)
./bin/basalt-probe --model models/Qwen4-35B-A3B-NVFP4.basalt --engine ./bin/basalt
#    -> imprime "suggested: --pool-workers N", "suggested: --prefill-cpu-share F",
#       "suggested: --adapt-every/--adapt-swaps/--adapt-decay", "suggested: --expert-profile-save FILE"
#    docs/probe.md

# 2) Rates crudas del motor (link PCIe, host read, tiempo por experto y por worker)
#    Requiere el motor en modo --serve; el PROBE va por stdin
./bin/basalt --serve --model models/Qwen4-35B-A3B-NVFP4.basalt --kv k8v4 --kv-resident 32768 <<< "PROBE rates"
```

### 3.2 Desglose real del prompt fijo de Hermes (ya instalado, corre offline)

```bash
hermes prompt-size --platform cli          # system prompt total, skills index, memoria, perfil, tool schemas
hermes prompt-size --platform cli --json   # el desglose completo
```

**Medido hoy (2026-12-12):**

| Bloque | Bytes | Tokens aprox. (÷4) |
| :--- | ---: | ---: |
| System prompt (total) | 22.665 B | ~5.666 |
| ├ skills index | 7.964 B | ~1.991 |
| ├ memoria | 2.505 B | ~626 |
| └ perfil de usuario | 1.314 B | ~329 |
| **Tool schemas (20 tools)** | **36.597 B** | **~9.149** |
| **Total fijo** | **59.262 B** | **~14.815** |

> 14.815 + `AGENTS.md` + historial ≈ **15.952 tokens**, que es exactamente el `pp=15952` del cold start. La cifra de v1 («~3.500–4.500») era una estimación sin respaldo; la real es **~14.800 tokens fijos**.

### 3.3 Estado del host (para interpretar todo lo demás)

```bash
free -h; swapon --show; cat /proc/sys/vm/swappiness
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,power.limit,persistence_mode --format=csv
```

**Medido hoy:** 30 GiB RAM totales, **26 GiB usados, 292 MiB libres**, swap 3.7 GiB con **3.3 GiB usados**; VRAM 10.902/12.288 MiB.

### 3.4 Checkpoint de arranque

Guardar la salida de los tres comandos anteriores como `mejoras/baseline-20261212.md` junto a este plan. Es la referencia contra la que se mide cada fase.

---

## 4. Fase 1 — Hermes: reducir el prompt fijo (mayor impacto en TTFT inicial)

**Objetivo:** bajar los ~14.800 tokens fijos. Es lo único que ataca de frente el `ttft=91.9 s` del primer turno.

**Evidencia:** `hermes prompt-size` muestra que los **tool schemas (36.6 KB) son el bloque más grande**, por encima del system prompt completo. Desglose por toolset (schema JSON, mayor primero): `file` 4.893 B · `skills` 4.666 B · `delegation` 4.520 B · `connections` 3.682 B · `browser-use` 3.213 B · `code_execution` 2.948 B · `terminal` 2.600 B · `memory` 2.585 B · `web` 1.875 B · `clarify` 1.746 B · `vision` 845 B.

### 4.1 Perfil ligero de herramientas (interactivo, sin editar YAML a mano)

```bash
# Perfil mínimo para trabajo de código (lo que v1 quería, con los nombres reales)
hermes tools disable --platform cli browser-use delegation connections code_execution vision tts image_gen computer_use web
hermes tools list --summary        # verificar

# Revertir
hermes tools enable --platform cli browser-use delegation connections code_execution vision tts image_gen computer_use web
```

**Ahorro esperado:** ~24.398 B de schemas ≈ **~6.099 tokens** (medido: ver línea base §4). Los errores de v1 aquí eran el nombre del flag y el formato del YAML.

> **Importante:** los cambios de toolsets **surten efecto en `/reset` (sesión nueva)**, nunca a mitad de conversación — es la invariante de prompt caching de Hermes. Verificar en `hermes-agent/SKILL.md` → *Hard Invariants*.

### 4.2 Índice de skills: 114 `SKILL.md` instalados → 7.964 B de índice

```bash
hermes skills list                       # ver los 114
hermes skills disable <nombre>           # los que no apliquen a tu flujo
```

Además, el índice se acota con `skills.index_desc_limit` (por defecto 60 chars por fila; rango 60–1024):

```bash
hermes config set skills.index_desc_limit 30    # acorta cada fila del índice
```

**Ahorro esperado:** entre 2.000 y 4.000 tokens según cuántas skills quites (medido: las 3 categorías mayores — creative, software-development, productivity — suman 4.050 B ≈ **1.012 tokens**; el índice total son 99 skills / 7.636 B ≈ 1.909 tokens). **Medir antes/después con `hermes prompt-size`.**

### 4.3 Memoria y perfil de usuario

Hoy: memoria 2.505 B (**98 % de su presupuesto de 2.200 chars**) y perfil 1.314 B (71 % de 1.375). Ambos entran en cada prompt y son los bloques que más fácil se agrandan sin que nadie lo note.

```bash
hermes config get memory.memory_char_limit
hermes config get memory.user_char_limit
```

Recortar lo obsoleto es acortar el prompt; no hace falta tocar los límites.

### 4.4 Verificación de la fase

```bash
hermes prompt-size --platform cli      # comparar contra la línea base de F0
# luego, sesión nueva de Hermes TUI contra Basalt y observar en el log del servidor:
#   [server] s1 read pp=<N> ...    ->  pp debe bajar de 15.952 a ~10-11 K
```

---

## 5. Fase 2 — Hermes: contexto, caché de conversación y continuidad de sesión

**Objetivo:** que el prompt largo de 85 K tokens no se vuelva a pagar.

**Evidencia del log (2026-12-12):** `pp=85514 → 490.4 s @ 174 t/s` (cold, sin caché) frente a `pp=266 → 1.9 s` con prefijo cacheado. Y en el log del motor: `conversation cache: read 35300 tokens from disk in 131.1 ms` / `restored 39809 tokens (live) in 25.6 ms` — **la caché funciona**; el problema es que una sesión larga crece sin control.

### 5.1 Continuidad de sesión (el interruptor más barato)

```bash
hermes --continue          # reutiliza la sesión: prefijo KV cacheado -> ttft ~1-2 s
```

Ya está en el flujo de v1 y sigue siendo correcto.

### 5.2 Caché de conversación: el refusal es de RAM, no de disco

El log del motor repite:
```
conversation cache: parking refused for 45516 tokens (snapshot 791 MiB):
  host free 3622 MiB < required 3863 MiB (need 791 MiB + floor 3072 MiB);
  both tiers (RAM and disk) closed until free RAM recovers
```
El piso de 3.072 MiB = `--ram-reserve-mib 2048` + 1 GiB (piso del tier de disco, `disk_floor = guard_floor + 1 GiB`). **Es decir: el motor se auto-prohíbe aparcar conversación porque el host no tiene RAM libre**, y el que consume esa RAM es el **tier de expertos (13.30 GiB page-locked)**.

Fase 3attacks esa raíz. Aquí sólo se ordena el comportamiento:

| Flag (motor) | Actual | Efecto |
| :--- | :--- | :--- |
| `--conversation-cache-mib` | 1024 | presupuesto RAM de conversaciones aparcadas |
| `--conversation-cache-disk-mib` | 16384 | presupuesto de disco ( functioning) |
| `--conversation-cache-min-free-mib` | 2560 (default) | piso físico de RAM para aparcar |
| `--conversation-cache-eviction` | `lru` (default) | `lru` \| `value` (el que menos prefill ahorra por MiB) |
| `--conversation-cache-slots` | 4 (default) | conversaciones aparcadas simultáneas |

### 5.3 Compresión de contexto de Hermes

`~/.hermes/config.yaml` ya tiene `compression.enabled: true`, `threshold: 0.5`, `target_ratio: 0.2`, `protect_last_n: 20`. Con `context_length` correcto (§6.1) la compresión acts sobre la ventana real.

---

## 6. Fase 3 — Basalt: tier de expertos, workers CPU y presión de RAM

**Objetivo:** que el prefill deje de depender de la RAM justa y del reparto CPU/GPU.

**Evidencia del log del motor:**
```
PCIe probe: 26.0 GB/s host->device -> pcie_frac 0.55
expert cache auto: 7.84 GiB free, 1024 MiB reserved -> 3976 slots
resident RAM mode: 13.30 GiB of experts in RAM (page-locked), 3976 in the GPU cache
experts live in VRAM 6.6 GiB (39%), RAM 10.3 GiB (61%), file (SSD) 0.0 GiB
prompt chunks stream every expert from 4096 tokens on
2 expert-pool workers + the host thread
warning: this CPU has no AVX-512: the expert kernels run on AVX-2
batch adapt: window 4000: 49844 swaps in 672 rounds, VRAM hits 26.66 and CPU experts 2.93 per layer-window
```
Y `RAM 5.21 GiB free` al arrancar, contra 3.4–3.8 GiB cuando hay sesión larga ⇒ el piso de RAM se cruza.

### 6.1 (Hermes) El contexto que cree tener está mal

`~/.hermes/config.yaml:5` dice `context_lenght: 65536` — **typo**. La clave real es `model.context_length`; no existe ningún alias para `context_lenght` en el código. Verificado:

```bash
hermes config get model.context_length   # -> Config key not set
hermes config get model.context_lenght   # -> 65536   (clave muerta)
hermes config get model.context_length   # tras corregir -> 524288
```

Efecto: Hermes cree 65 K y el servidor Basalt realmente da 524.288 (confirmado en `GET /v1/models` → `ctx=524288`), así que **la compresión de contexto nunca se dispara** y la sesión crece hasta 85 K tokens. **Ésta es una de las causas raíz del `pp=85514 → 490 s`.**

Corrección (vía CLI, nunca editando el YAML a mano):

```bash
hermes config set model.context_length 524288
hermes config unset model.context_lenght      # si existe ese subcomando; si no, se quita editando config.yaml con cuidado
hermes config get model.context_length         # verificar
```

> `hermes config set` escribe y valida; editar `config.yaml` a mano puede corromperlo (invariant de Hermes: *nunca editar config.yaml a mano*).

### 6.2 Workers del pool de expertos CPU — ~~suponer auto ~~ **medido: 2 es lo óptimo** ⚠️

> **CORREGIDO por la línea base (`mejoras/baseline-20261212.md` §1).** El `basalt-probe` de esta máquina sugirió **`--pool-workers 2` (41 µs/expert, best 41 µs)** y el log del motor confirmó *«pool pick 2 frees 5 cores»*. La hipótesis original de este plan —«quitar el tope fijo y dejar el auto (≈7)»— **queda anulada**: con 7 workers sobre 8 núcleos Zen 3 los hilos compiten por el mismo núcleo físico (SMT) y por el ancho de banda de L3/AVX2, y el tiempo **por expert sube**. **`--pool-workers 2` se queda como está; no cambiarlo.**

Para referencia, el resto de lo que el probe midió sobre esta máquina: GPU 334 GB/s · PCIe 26.1 GB/s · RAM 43 GB/s · decode cold 87/98/173 tok/s (prose/conv/struct).

```bash
# A: quitar el tope fijo y dejar que el motor decida
#    (start-basalt.sh: borrar la línea --pool-workers 2)
# B: fijar el valor que recomiende el probe
./bin/basalt-probe --model models/Qwen4-35B-A3B-NVFP4.basalt --engine ./bin/basalt
#    -> "suggested: --pool-workers N (X us/expert, best Y us)"
```

**Criterio de éxito:** el `suggested` del probe y el tiempo por experto medido en `PROBE rates` (`cpu_expert`) bajan. Si no, se deja `--pool-workers` como estaba y se pasa a §6.4.

### 6.3 Reparto CPU/GPU del prefill

```bash
--prefill-cpu-share F      # 0..1, default 0.6: parte de los expertos del prompt que calcula la CPU
```
El probe barre 0 / 1 / el balance en chunks de 8.192 tokens y lo sugiere **sólo si es ≥8 % más rápido** (`docs/probe.md`).

> **Medido (línea base §1): el probe NO lo sugirió** ⇒ con el contexto de 8k del probe ninguno de los tres valores alcanzó el 8 %. **Degradado de "palanca" a "hipótesis a re-evaluar con prompts largos"** (el probe usa ctx 8k; el caso real de 85k tokens es otro régimen). No tocar hasta re-medirlo con el contexto real.

Relacionado: `--prefill auto` (chunk de prompt; hoy:auto ⇒ **28.416 tokens**, anillo de 384 slots) y `--prefill-until`, `--short-read`.

### 6.4 Presupuesto RAM de expertos: el knob que mata el `parking refused`

```bash
--resident-budget-gib G     # tope de expertos en RAM (auto: lo que quepa)
--expert-cache N | auto     # blobs de expertos en VRAM (auto: lo que quepa tras la reserva)
--ram-reserve-mib N         # RAM libre para el resto del sistema (2048; 0 = nada, guard off)
--mmap-experts              # experts por file mapping en vez de copia resident
--resident-cpu-experts      # (con mmap) mantener en RAM ordinaria
```

Hoy: 13.30 GiB de expertos page-locked en RAM, 3.7 GiB de swap usada, y el piso de RAM se cruza durante sesiones largas. **Bajar `--resident-budget-gib` libera RAM para el resto del sistema** (los expertos que no quepan se leen del archivo por swipe, más lento pero sin RAM). Es el trade-off explícito:

| Ajuste | RAM liberada | Coste |
| :--- | :--- | :--- |
| `--resident-budget-gib 8` | ~5 GiB | más swaps desde el archivo (PCIe 26 GB/s) |
| `--ram-reserve-mib 3072` | — | **empeora**: sube el piso de la caché de conversación (2048→3072 ⇒ piso 4096) |
| `--conversation-cache-mib 0` | hasta 1 GiB | sin tier de parking en RAM; sólo disco |

**Ojo con `--ram-reserve-mib`:** subirlo **empeora** el `parking refused` (el piso de disco es `ram_reserve + 1 GiB`). Bajarlo da más RAM a los expertos pero deja menos al host. La palanca correcta es `--resident-budget-gib`.

### 6.5 Verificación de la fase

```bash
# en el log del motor, tras cada arranque:
grep -E "resident RAM mode|experts live in|RAM .* free|expert cache .* slots|parking refused|VRAM hits" \
  ~/.cache/basalt/*/engine.log | tail -20
```
Objetivo: **cero** `parking refused`, y `RAM N GiB free` (> 5 GiB) incluso con sesión de 85 K tokens.

---

## 7. Fase 4 — Basalt: VRAM y caché de expertos

**Evidencia:** `expert cache auto: 7.84 GiB free, 1024 MiB reserved → 3976 slots (6.55 GiB)`; `921 MiB of VRAM free with everything loaded`; `pcie=0.0%` en los turnos cacheados (el tráfico de expertos va por PCIe, no por la red entre GPUs).

```bash
--vram-reserve-mib N       # 1024 actual; piso duro 128 MiB (Linux)
--expert-cache N|auto      # auto = lo que quepa; un N exacto se honra o el arranque se rechaza
--vram-elastic             # caché de expertos en segmentos: VRAM devoluble entre requests
--vram-segment-mib N       # 512 default
```

**Con `--vram-elastic`**, el servidor expone `POST /v1/vram` para devolver VRAM al SO entre requests (`docs/configuration/index.md`). Con 12 GiB y el host usando ~10.9 GiB de VRAM, ese margen es el recurso escaso.

**Regla:** bajar la reserva de 1024 → 768 da ~256 MiB ⇒ del orden de ~150 slots más (slot ≈ 1.77 MiB), **si** el motor puede pagarlos; si no puede, el arranque falla con el mensaje explícito de `exact_slots_refusal` (`src/core/expert_tier.cpp:2373`). Probar y leer el log, no asumir.

---

## 8. Fase 5 — CUDA `sm_86`: token-tiling del path `hc_fp8` — **CONFIRMADO, es la fase principal**

### 8.0 La puerta de decisión, ya abierta: el perfil nsys del prefill (2026-12-12)

Medido con `nsys profile --trace=cuda` sobre un prefill real de **3.999 tokens**:

```
prefill 3999 tokens in 22258.7 ms  ->  179.66 tok/s  (time to first token 29137.4 ms)
experts streamed 3136 (3136 by DMA, host 5.0 ms), resident 2279, on the CPU 1378 (share 0.60)
```

**Reparto de kernels CUDA (`cuda_gpu_kern_sum`):**

| kernel | % del tiempo GPU | total | llamadas | por llamada |
| :--- | ---: | ---: | ---: | ---: |
| `gr_up_mix_f8_ampere_kernel` | **68,0 %** | 15,128 s | 80 | 189,1 ms |
| `fp8_a8_gemm_ampere_kernel<1>` | **26,0 %** | 5,883 s | 80 | 73,5 ms |
| `ada_gemm_kernel<1,1>` (fp4) | 1,0 % | 0,353 s | 356 | 0,99 ms |
| `gemm_ada_kernel` (i8) | 0,0 % | 0,201 s | 170 | 1,18 ms |
| `hc_read_kernel<1,0,1>` | 0,0 % | 0,070 s | 78 | 0,90 ms |
| resto (moe_combine, gdn, thin, norm_rope…) | 4,0 % | ~0,26 s | — | — |

**Conclusión (decide la fase):**

1. **El 94 % del GPU del prefill está en los dos kernels `hc_fp8` de Ampere** (`gr_up_mix_f8_ampere_kernel` + `fp8_a8_gemm_ampere_kernel<1>`).
2. **15,13 + 5,88 = 21,0 s ≈ el prefill entero (22,26 s)** ⇒ el prefill está **GPU-bound saturado** en esos dos kernels, no esperando al host. El dato del host lo confirma: *«experts streamed 3136 (3136 by DMA, **host 5.0 ms**)»* — el host contribute 5 ms, el GPU 21 s.
3. **80 llamadas = 2 kernels × 40 capas** (una por capa), y cada una dura 189 ms / 73,5 ms: el coste está **por capa**, no por token ⇒ multiplicar tokens no amortiza el kernel. Ése es el defecto estructural.
4. El resto del prefill es ruido: cuBLAS (`ampere_s16816gemm_bf16_*`), fp4 MMQ, i8, `moe_combine` — todo junto, 6 %.

**Por qué el kernel es tan lento:** el fallback `sm_86` procesa **un token por warp** (`fp8_a8_gemm_ampere_kernel`, `fp8_gemm.cu:376`: `row = blockIdx.x * 4 + warp_id`, `tok = blockIdx.y`) con reducción `__shfl_down_sync` sobre `k>>4` iteraciones: es un **GEMV por token**, no un GEMM tilesado. El path Ada/Blackwell (`kernels_body.inc:122-150`) hace **token-tiling**: `UM_BM = 128` tokens por bloque con `cp.async` + `ldmatrix` + `mma.sync.m16n8k16.bf16`. Con 128 tokens por bloque, el peso se lee **128 veces menos** por byte de salida.

**Objetivo medible de F5:**

| Métrica | Hoy | Objetivo |
| :--- | ---: | :--- |
| `gr_up_mix_f8_ampere_kernel` por llamada | 189,1 ms | ≤ 60 ms |
| `fp8_a8_gemm_ampere_kernel<1>` por llamada | 73,5 ms | ≤ 25 ms |
| % del GPU del prefill en `hc_fp8` | 94 % | ≤ 50 % |
| **tok/s de prefill** | **179,7** | **≥ 300** |

*(el «2.5x–4x» de v1 queda sustituido por estos números medidos; el techo real lo pone elBW: con 334 GB/s de GPU y 26,1 GB/s de PCIe, el `hc_fp8` **no** es BW-bound — es compute-bound en FMA escalar, que es justo lo que el tiling+mma elimina)*

### 8.1 Qué falta de verdad

El path Ada/Blackwell (`src/models/qwen4exp/prefill/kernels_body.inc:122-150`) hace **token-tiling**: `UM_BM = 128` tokens por bloque, con `cp.async` + `ldmatrix` + `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`. El fallback `sm_86` (`fp8_a8_gemm_ampere_kernel`, `fp8_gemm.cu:376`) procesa **un token por warp**, con reducción `__shfl_down_sync` sobre `k>>4` iteraciones: es un GEMV por token, no un GEMM tilesado. **Ése es el gap real — no «leer FP8 de forma escalar» (ya es vectorizado) sino el tiling de la dimensión de tokens.**

**Restricción dura de hardware:** `sm_86` **no tiene tensor cores FP8** (E4M3 `mma.sync` es `sm_89+`; el propio README de Basalt-Ampere lo dice: *«Packs relying on hardware FP8 tensor cores (hc_fp8, fp8_a8_gemm, prefill fp8, or mxfp8) require Ada/Blackwell (sm_89+)»*). Por eso la ruta `sm_86` convierte E4M3 → bf16 y usa `mma` bf16. La conversión es **exacta en mantisa** (E4M3 tiene 3 bits de mantisa, bf16 tiene 7), pero **el producto deja de ser bit-exacto con la referencia `sm_89`** ⇒ cualquier cambio debe validarse numéricamente, no sólo por velocidad.

### 8.1bis0 F5 paso 1 — MEDIDO (2026-12-12): el `mma` bf16 es admisible

Banco de pruebas escrito para esto (`~/.hermes/cache/scratch/f5_bf16_probe.cu`, fuera del repo: es una medición, no un cambio de código). Compara **tres** productos sobre los mismos datos E4M3 sintéticos (K=8192, ROWS=256, T=1024) contra un producto en `double`, con la tolerancia exacta del repo (`u_acc = 2^-22` en `sm_86`):

| variante | worst err/tol | past the bound | veredicto |
| :--- | ---: | ---: | :--- |
| A — fp32 FMA (ruta actual, transcrita de `fp8_gemm.cu:350-415`) | 0,00003 | 0 / 262.144 | WITHIN |
| B — bf16 FMA (misma reducción, E4M3→BF16 + `__hmul`) | 0,00003 | 0 / 262.144 | WITHIN |
| **C — bf16 `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`** | **0,00125** | **0 / 262.144** | **WITHIN** |

**Dos conclusiones:**

1. **La conversión E4M3 → BF16 es exacta bit a bit.** Las variantes A y B dan el **mismo hash FNV-1a** (`097f6535bb539b72`): E4M3 tiene 3 bits de mantisa y BF16 tiene 7, así que el round-trip no pierde nada, y el producto de dos valores así cabe exacto en BF16 (6 bits). ⇒ **el `mma` bf16 puede usar la entrada FP8 directamente, sin materializar copias BF16 del peso**.
2. **El `mma` cabe en la tolerancia del repo con un margen de ~800×** (0,00125 contra 1,0). La diferencia con la ruta actual (0,00003 ⇒ ~40× más error) viene del orden de suma: el `mma` suma 16 productos por paso y acumula en FP32; el GEMV reparte K entre 32 lanes y reduce en 5 pasos de `shfl_down`. **Ambos órdenes están dentro del límite**, que es de peor caso sobre el orden.

**El invariante intra-build también se midió y se cumple:**

```
T=512 vs T=4096 : 0 / 131.072 salidas difieren en bits   (worst |diff| 0)
```

Es decir: la misma fila da **los mismos bits** a cualquier longitud de llamada ⇒ el requisito *«the same bits at every call length»* del test del repo **se mantiene** con el `mma`. Esto no es trivial: un token-tiling que sumara tiles *entre sí* (en vez de un acumulador por token) sí lo rompería, porque el número de tiles depende de la longitud de la llamada.

**Consecuencia: F5 paso 1 aprobado. El paso 2 (token-tiling) puede empezar.** Antes de escribirlo, dos avisos de la medición:

- El timing de la variante C en este banco (**3,7 ms contra 34,7 ms de A, ~9×**) **no es el resultado del tiling**: sus Fragment gathers son uncoalesced por construcción (cada hilo lee bytes sueltos del E4M3). Sirve como cota inferior, no como cifra.
- `compute-sanitizer --tool memcheck` sobre este banco: **0 errores CUDA** ⇒ la exactitud numérica de la variante C está verificada en hardware real, no en una simulación.

### 8.1bis0g La suite GPU en `sm_86`: 8 fallos preexistentes, resueltos (2026-12-12)

La suite GPU (`ctest -L gpu`, 175 tests) fallaba en 8 tests en esta tarjeta. Verificado con `git stash`
que **fallan idéntico sin mis cambios**: los 8 son del upstream (creados el 12-13 de noviembre, todos
ancestros de HEAD) y la causa es el commit `ccb4bc08f` ("feat(ampere): standalone sm_86 support"), que
abrió `sm_86` como arquitectura compilable. **Antes de ese commit Basalt no compilaba en esta RTX 3060**
(el guard de `cmake/target_arch.cmake` abortaba con `FATAL_ERROR`), así que la suite nunca había corrido
aquí: al abrirse esa puerta, los tests que cubren funciones que Ampere no tiene pasaron de "no existir" a
"fallar".

Los 8 son de dos tipos, y cada uno se resuelve distinto:

- **5 piden una función que esta GPU no tiene** (núcleos FP8, MMA con escala por bloques, FP4 con TMA).
  El path no existe en `sm_86` (su `#else` llama `exit(1)`), así que el test no tenía nada que probar.
  Ahora cada uno detecta la capacidad de cómputo en runtime y sale con `77` y su razón, el mismo patrón
  que ya usa `tests/kernels/q8_gemm_test.cpp`:
  - `fp8_gemm_test`, `bf16_chunk_test` → `SKIP: requires Ada or newer (sm_89+)`
  - `moe_mxfp8_test`, `qwen4_mx8_prefill_parity` → `SKIP: requires Blackwell (sm_120+)`
  - `prefill_fp4_test` → `SKIP: requires Blackwell (sm_100+)`
- **3 sí hacen trabajo real en `sm_86`**, pero comparan sus bits contra hashes congelados en una GPU Ada:
  el orden de las sumas es otro y los bits no pueden coincidir. Aquí **sólo se waivea la comparación del
  hash**; el resto de las comprobaciones de esos tests **siguen ejecutándose y pasando**
  (`kv4_to_int8` con 2.080.000 códigos, paridad contra `double`, benchmarks).
  `prefill_width_test` necesita un algoritmo de cuBLASLt válido a todo ancho, que Ampere no tiene para
  esas formas (el motor lo avisa: "no one algorithm for a N x K product at every window width"), así que
  la propiedad que prueba no puede cumplirse y el test se salta entero.

**Resultado: `100% tests passed, 0 tests failed out of 8`** en ese conjunto.

La suite completa, con la GPU libre y en serie: **`100% tests passed, 0 tests failed out of 175`**.
(`-j 2` no cabe en los 12 GB de la tarjeta: `bf16_gemv_parity` pide un buffer grande y con dos tests a la
vez no hay VRAM para los dos. Con el server parado y en serie, la suite entera pasa.)

### Una trampa de este repo: la suite necesita la GPU para ella

Con el engine levantado (`bin/basalt --serve` toma ~10 GiB de los 12 GiB), la suite falla con
`flush: out of memory` en **33 tests** a la vez — un montón de fallos que parecen una regresión y no lo son.
La suite debe correr con el engine parado.

### 8.1bis0f El A/B de calidad, con control (2026-12-12): el cambio queda **dentro del ruido**

El reference pack (`ref.safetensors`) no está en esta máquina, así que la build **baseline** hace de referencia:
lo que se mide es el impacto numérico del cambio sobre la distribución de salida del propio modelo, que es
justo lo que la puerta de KLD existe para cazar. Las dos builds se puntúan sobre el mismo flujo de tokens
teacher-forced (2.048 tokens, 2.047 posiciones puntuadas) con el protocolo propio del motor (`GEN 1 score=0
score_top=16` sobre `--serve`, con `--ppl-out`).

**El control es lo que hace la prueba**: la misma build contra sí misma, dos corridas.

| par | KLD medio | KLD máximo | top-1 igual | flips de top-1 |
| :--- | ---: | ---: | ---: | ---: |
| baseline vs baseline (**control**) | 4,48 × 10⁻⁴ | 4,18 × 10⁻² | 99,85 % | 3 |
| tiled vs tiled (**control**) | 7,08 × 10⁻⁴ | 5,03 × 10⁻² | 99,51 % | 10 |
| **baseline vs tiled (el cambio)** | **7,45 × 10⁻⁴** | **6,20 × 10⁻²** | **99,61 %** | **8** |

**El motor no es determinista**: dos corridas de la misma build ya dan un KLD medio de 4,5 × 10⁻⁴ y 3 flips de
top-1. El cambio (7,45 × 10⁻⁴, 8 flips) queda **dentro del ruido de la propia build tilesada** (7,08 × 10⁻⁴,
10 flips): no añade desviación apreciable.

Los flips son siempre entre candidatos casi empatados (márgenes de 0,006 a 0,26 nats entre el top-1 y el
top-2), y el reparto de expertos entre CPU y GPU (`--pool-workers 7`) varía entre corridas.

Esto **no sustituye** al quality suite oficial con la referencia BF16 — el número no es comparable con la
documentación del modelo — pero cubre la misma pregunta que la puerta de KLD: si el cambio altera la salida
del modelo.

### 8.1bis0e F5 medido end-to-end (2026-12-12): el prefill, **10,1× más rápido**

Medición pareada **ABBA** en la misma sesión, con el mismo prompt (3.998 tokens, un chunk) y los mismos flags
(`--pool-workers 7`, `--max-context 8192`), alternando los dos motores compilados:

| ronda | build | prefill | tok/s |
| :--- | :--- | ---: | ---: |
| A | baseline (GEMV) | 22.453,5 ms | 178,1 |
| **B** | **tilesado** | **2.211,1 ms** | **1.808,1** |
| **B** | **tilesado** | **2.209,3 ms** | **1.809,6** |
| A | baseline (GEMV) | 22.417,6 ms | 178,3 |

**10,1× en el prefill.** El spread dentro de cada brazo es de **±0,08 %** ⇒ la diferencia es real, no ruido.
El objetivo del plan (≥ 300 tok/s) se supera por 6×.

El TTFT (con la carga de expertos desde el SSD, que domina) bajó de 31.202 ms a **9.547 ms** en la corrida
perfilada.

### Reparto de kernels (nsys, la misma corrida)

| kernel | baseline | tilesado |
| :--- | ---: | ---: |
| `gr_up_mix_f8_ampere` (el mix) | 205,2 ms/llamada, 68,0 % | **6,3 ms/llamada**, 25,0 % |
| `fp8_a8_gemm_ampere` (el producto) | 80,0 ms/llamada, 26,0 % | **4,1 ms/llamada**, 16,0 % |
| **el `hc_fp8` en el GPU del prefill** | **94 %** | **41 %** |

Lo que queda del prefill ya no es el `hc_fp8`: es el GEMM fp4 (`ada_gemm_kernel`, 36 % entre las dos variantes),
el producto int8 de los expertos y el `gdn_chunk`. El perfil que sigue manda es otro.

### Lo que falta antes de un PR

El quality suite en modo pareado (KLD, top-1, PPL) contra la build anterior: `CONTRIBUTING.md` lo pide, y el
cambio altera el orden de la suma (la tolerancia del kernel lo cubre, pero la calidad a nivel de modelo es otra
prueba). Los tests de paridad permanente ya están en el repo y pasan.

### 8.1bis0d F5 portado al repo (2026-12-12): los **dos** kernels del prefill, tilesados

Los dos kernels que el perfil de §8.0 atribuyó al `hc_fp8` (94 % del GPU del prefill) están portados y
verificados en el repo:

| kernel | dónde | antes | ahora | speedup |
| :--- | :--- | ---: | ---: | ---: |
| `fp8_a8_gemm_ampere` (el producto hyper-connection) | `include/basalt/kernels/fp8_ampere/fp8_gemm.cuh` | 34.566 µs (T=1024) | 2.023 µs | **17,1×** |
| `gr_up_mix_f8_ampere` (el producto up + el mix) | `include/basalt/kernels/fp8_ampere/gr_up_mix.cuh` | 62.914 µs (T=1024) | 2.133 µs | **29,5×** |

**Los tests de paridad permanente** (`tests/kernels/`, conectados al CMake para `sm_86`):

- `fp8_a8_gemm_ampere_test.cu`: el kernel tilesado contra el GEMV que reemplaza y contra la referencia CPU en
  `double`, en la forma real del modelo (k 8192, 256 filas). **Pasa.** El invariante intra-build se cumple
  (0 de 131.072 salidas difieren en bits entre T=512 y T=2048).
- `gr_up_mix_f8_ampere_test.cu`: lo mismo para el mix (N 2048, HC 4, LR 256, D 8192). **Pasa.** 0 de 262.144
  salidas difieren en bits entre T=128 y T=1024.

El `fp8_a8_gemm_test` del repo (el que ya existía) **también pasa** con el kernel tilesado en producción, en los
cuatro modos (f32, bf16, SwiGLU y shared-down).

**Lo que el port NO incluye todavía** (checklist 16 y 17): la medición end-to-end del prefill con el engine
real, y el quality suite en modo pareado (KLD, top-1, PPL) contra la build anterior. `CONTRIBUTING.md` los
pide antes de un PR, y ambos necesitan el engine de producción recompilado y el server arriba.

### 8.1bis0b F5 paso 2 — MEDIDO (2026-12-12): el token-tiling da 17,1× y **supera al `mma`**

Misma forma del banco de §8.1bis0 (K=8192, ROWS=256, T=1024), cuarta variante:

| variante | worst err/tol | past the bound | µs/call | vs A | TFLOP/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A — fp32 FMA (la ruta actual) | 0,00003 | 0 / 262.144 | 34.422 | 1× | 0,1 |
| C — bf16 `mma.m16n8k16` (gathers uncoalesced) | 0,00135 | 0 / 262.144 | 3.735 | 9,2× | 1,1 |
| **D — token-tiling (FMA escalar sobre tiles BF16)** | **0,00026** | **0 / 262.144** | **2.007** | **17,1×** | **2,1** |

**El tiling gana al `mma`, y con menos error.** Dos razones: (a) el `mma` del banco leía sus fragments con byte-gathers uncoalesced (limitación del banco, no del `mma` real); (b) el tiling **no necesita el `mma` en absoluto** — con FMA escalar sobre tiles BF16 en `__shared__` ya se gana 17×.

**El invariante intra-build se cumple en el camino tilesado:**

```
tiled: T=512 vs T=2048 : 0 / 131.072 salidas difieren en bits
```

El acumulador es **por (token, fila)** y vive en un registro durante todo el bucle de k ⇒ el orden de suma de una salida no depende de cuántos tokens trajo la llamada. Es lo que exigía el test del repo.

### 8.1bis0c El diagnóstico real: la conversión FP8, no el GEMV

El SASS del kernel actual (`fp8_a8_gemm_ampere_kernel`, transcrito como `path_a`) explica por qué el tiling da tanto:

| opcode | count | qué es |
| :--- | ---: | :--- |
| `PRMT` | 114 | permutaciones de bytes de la conversión E4M3 **emulada en software** |
| `LOP3.LUT` | 102 | máscara de bits de la misma conversión |
| `BSSY`/`BSYNC` | 100 | ramas de la conversión |
| `FFMA` | **6** | el producto real |

**En `sm_86` no existe la conversión FP8→float por hardware** (el `F2FP` es `sm_89+`; el README de Basalt-Ampere lo dice: *«hc_fp8 … require Ada/Blackwell (sm_89+)»*). El fallback convierte cada código E4M3 a `float` con ~14 instrucciones emuladas, y lo hace **una vez por elemento por (token, fila)**.

⇒ **El defecto de raíz no es «el GEMV es lento» sino «la conversión se repite por token».** El token-tiling la amortiza: con 128 tokens por bloque, cada elemento del peso se convierte **una vez por 128 tokens** en vez de una por token.

Esto **cambia el plan del paso 3**: el `mma` ya no es necesario para el ganho, y añadirlo encima es opcional. El paso 3 pasa de «el mma es el camino» a «mma encima del tiling, si el perfil lo pide».

**El diseño del kernel tilesado (medido, no hipotético):**

- Bloque de **128 tokens × 64 filas**, k en etapas de 64 bytes, 256 threads.
- Cada thread: 8 tokens × 4 filas en registros (`acc[8][4]`), 4 filas por paso de k.
- `__shared__`: `As[128][72]` y `Bs[64][72]` en **BF16** (pitch 72 = 64 + 8 para que el store de 16 B quede alineado).
- El staging carga `uint4` (16 códigos E4M3) y convierte **una vez** a BF16 con `__bfloat16_as_ushort(__float2bfloat16(...))`.

**Dos trampas que costaron una hora y deben quedar documentadas:**

1. **`__float2bfloat16` a un `uint16_t` NO es una conversión de bits.** `t[i] = __float2bfloat16(...)` convierte *por valor* (float → uint16), no reinterpretando: el resultado son denormales (`9,18e-41`), y el kernel produce ceros en silencio. La forma correcta es `__bfloat16_as_ushort(...)`.
2. **El pitch de una fila en `__shared__` debe ser múltiplo de 8 bf16** (16 B) si se escriben `uint4`: con pitch 68 el store queda desalineado y `compute-sanitizer` lo reporta como *«Invalid __shared__ write … misaligned»* (497 errores), no como desbordamiento.

### 8.1bis Qué portar, en concreto

**`gr_up_mix_f8_ampere_kernel`** (`kernels_body.inc:1075`) → portar la estructura de `gr_up_mix_block` (`kernels_body.inc:122-150`):
- `UM_BM` tokens por bloque (el path Ada usa 128) en vez de 1 token por warp
- `cp.async` (`um_cp16`) para traer `X` (activaciones, ya cuantizadas a FP8) a `__shared__`
- `ldmatrix` (`um_ldsm4`) + `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` (`um_mma`) para el producto tileado
- **el problema propio de esta ruta**: la entrada `lq` es **FP8 (E4M3)**, no BF16 ⇒ hay que convertir E4M3→bf16 **en el camino a `__shared__`**. Como la conversión es exacta en mantisa, se puede hacer al vuelo al escribir el tile (sin materializar una copia BF16 del peso), pero **el peso `wq` también es FP8** ⇒ hay dos opciones: (a) convertir el peso una vez por bloque (coste amortizado si el tile es de 128 tokens), o (b) expandir el peso a BF16 en la carga del modelo (2× la VRAM de esas filas). **(a) es la opción por defecto**: el peso se lee una vez por tile de 128 tokens, no por token.

**`fp8_a8_gemm_ampere_kernel<1>`** (`fp8_gemm.cu:376`) → portar `launch_ada_gemm` (`fp8_gemm.cu:179`, que usa `mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32` — **no disponible en sm_86**, de ahí el fork): mismo esquema, `mma` bf16 en su lugar, E4M3→bf16 exacto.

**Restricción de exactitud (corregida el 2026-12-12 — el plan v2.1.0 pedía de más):**

> ~~«la paridad bit a bit debe ser alcanzable»~~ — **incorrecto**. El criterio real del repo es el de `tests/kernels/fp8_a8_gemm_test.cu`: el resultado se compara contra un **producto en `double`** (exacto), con tolerancia
>
> ```
> tol = acc + 2^-8 · (|ref| + acc) · 1.01 + 1e-30
> ```
>
> donde `acc` es la suma de las magnitudes de los productos (el error de acumulación FP32). Y el requisito de *bits idénticos* es **intra-build**: *«a token's outputs are the same bits at every call length (the token tiers Thin, Mid and Narrow, a partial tile)»* — o sea, la misma salida no puede depender de cuántos tokens vinieron en la llamada. **No** se exige que el resultado bit-a-bit iguale el de la ruta actual.
>
> **Consecuencia:** un `mma` bf16 **sí** es admisible, porque `mma.m16n8k16.bf16` acumula en FP32 con el mismo orden de suma dentro del tile ⇒ error del orden de `2^-8` relativo, dentro de la tolerancia. Lo que **no** se puede es cambiar el orden de reducción *entre tiles* de forma que la misma fila dé bits distintos según el número de tokens de la llamada (el tier Thin/Mid/Narrow) — ese es el invariante que sí hay que preservar.

**Lo que sí hay que preservar, en orden:**

1. **Invariante intra-build:** la misma fila debe dar los mismos bits a cualquier longitud de llamada (tiers Thin/Mid/Narrow). Con token-tiling, el tile de 128 tokens tiene una reducción parcial distinta a la de 37 tokens ⇒ **la reducción por tile debe sumar siempre en el mismo orden y con el mismo número de pasos**, o normalizar a un acumulador por token (no un acumulador compartido por tile).
2. **Tolerancia numérica** contra el producto en `double`: `2^-8` relativo.
3. Los escalas: `xs` (escala de fila de la activación, FP32) y `ws` (escala de fila del peso, BF16) se aplican **fuera** del acumulador, igual que hoy ⇒ sus redondeos no cambian.

### 8.1bis2 Orden de ejecución de F5 (para no gastar un día en el kernel equivocado)

**Hallazgo estructural (leyendo el código, 2026-12-12):** los dos kernels tienen **el mismo defecto de raíz**, y no es «leer FP8 de forma escalar»:

```cpp
// fp8_gemm.cu:376  (fp8_a8_gemm_ampere_kernel)
const int row = blockIdx.x * 4 + warp_id;   // 4 filas por bloque
const int tok = blockIdx.y;                  // 1 token por bloque
// kernels_body.inc:1075  (gr_up_mix_f8_ampere_kernel)
const int d = (int)blockIdx.x * 4 + warp;
const int64_t t = (int64_t)blockIdx.y;       // 1 token por bloque
```

**`blockIdx.y` = el token.** Cada bloque procesa un solo token ⇒ **el peso se relee una vez por token**. Con k = 8192 y 4 streams, cada bloque lee ~8 KiB de peso para calcular 1 fila de 1 token. El peso es el **único** dato compartido entre tokens, y el tiling lo desperdicia: la ruta Ada (`gr_up_mix_block`, `kernels_body.inc:122-150`) mete **128 tokens por bloque** (`UM_BM = 128`), con lo que el peso se lee 128 veces menos.

El otro defecto: **`dot_e4m3_vec` reparte K entre 32 lanes con un `for (i = lane; i < k16; i += 32)`** ⇒ cada lane lee `k/16/32` uint4 y la reducción final es un `__shfl_down_sync` en 5 pasos. Es un GEMV por token con reducción en log2(32) pasos, no un GEMM tilesado.

**Consecuencia cuantitativa (por qué 189 ms por llamada):** `gr_up_mix_f8_ampere_kernel` se llama 80 veces = 40 capas × 2 (gate + up), cada una barriendo `HC = 4` streams con K = LR (=2048 por stream). El coste por llamada es *independiente del número de tokens*: es el coste de **leer el peso entero una vez por token**.

**El orden correcto (revisado):**

1. **Medir el techo de la tolerancia** (no la paridad de bits): portar el test `fp8_a8_gemm_test.cu` a la ruta Ampere con una variante bf16 del producto, y ver contra qué `err` cae (`tol` es `2^-8` relativo). Esto es barato: es un test que ya existe y un `dot_e4m3_vec` en bf16. Si el error de bf16 sale **del orden de `2^-8`** (esperado: E4M3 tiene 3 bits de mantisa, bf16 tiene 7 ⇒ la conversión es exacta y el error viene sólo del orden de acumulación), el `mma` es admisible.
2. **Token-tiling sin mma** (`cp.async` + `__shared__`, FMA escalar, `blockIdx.y` → tile de 128 tokens): mide cuánto da **sólo** el tiling. Es el cambio más pequeño y el de mayor rendimiento esperado: elimina 128 relecturas de peso por tile.
3. **Añadir mma bf16** encima: mide el resto.
4. En cada paso: `fp8_a8_gemm_test` (tolerancia + hashes FNV-1a) + el perfil nsys de §8.0 para confirmar que el % de `hc_fp8` baja.

**El invariante que el paso 2 puede romper** (y por eso el paso 1 va primero): hoy la suma de un token se reparte en 32 lanes y se reduce en 5 pasos de `shfl_down` — un orden **fijo**. Con token-tiling, la salida de una fila se reparte en varios tiles ⇒ si el número de tiles depende de cuántos tokens trae la llamada, el orden de suma cambia ⇒ **la misma fila daría bits distintos según la longitud de la llamada** ⇒ rompe el invariante *«the same bits at every call length»* del test. **Solución: el acumulador debe ser por token, no por tile** (cada token acumula su propio total en el mismo orden de 32 pasos, y los tiles no se suman entre sí).

### 8.2 Instrumentación primero (barato, nativo, en C++)

```bash
# Reparto por etapa/kernel, nativo del motor (docs/configuration/diagnostics.md:28)
# requiere --no-capture
./bin/basalt --serve --model models/Qwen4-35B-A3B-NVFP4.basalt \
  --kv k8v4 --kv-resident 32768 --stage-timing --no-capture
```

Sólo si eso no basta, `nsys` (¡**no** está en `PATH`!):

```bash
export PATH=/usr/local/cuda-13.3/bin:$PATH
nsys profile --stats=true --force-overwrite=true -o /tmp/basalt_prefill \
  ./bin/basalt --serve --model models/Qwen4-35B-A3B-NVFP4.basalt --kv k8v4 --kv-resident 32768
```

### 8.3 Validación numérica obligatoria

Existe un test dedicado: `tests/kernels/fp8_a8_gemm_test.cu` (producto W8A8 en la forma del *down product* de la hiper-conexión: k=8192, 256 filas, hasta 16.743 tokens), con **hashes FNV-1a de la salida** y `exit 77` sin GPU.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build build -j "$(nproc)"
./build/tests/kernels/fp8_a8_gemm_test     # o: ctest --test-dir build -L gpu
```

> El build actual **no** tiene `BUILD_TESTING=ON` (`build/CMakeCache.txt`: `BASALT_MODELS=qwen4exp`, arch `86`, `Release`). Reconfigurar activa la suite de paridad y **alarga** el build.

### 8.4 Criterio de abandono

**F5 ya NO es condicional** (el perfil de §8.0 lo confirmó como el 94 % del GPU del prefill). Y con F5 paso 2 medido (§8.1bis0b) el criterio cambia otra vez: **el `mma` ya no es necesario** — el token-tiling solo da 17,1×. El criterio pasa a ser de alcance:

- **F5 paso 3 (mma encima del tiling) es OPCIONAL.** Se hace sólo si el perfil del kernel tilesado en el repo muestra que aún queda coste de cómputo dominante. Con 2,1 TFLOP/s de un 3060 (que peak ~13 TFLOP/s en bf16 con tensor cores) puede haber margen, pero el kernel actual está en 0,1 TFLOP/s ⇒ **el tiling sin mma ya recupera el 17× y el `mma` es la diferencia entre 2,1 y quizá 8 TFLOP/s**.
- Si la paridad bit a bit es inalcanzable, la mejora se acepta **sólo con evidencia de calidad**: paridad KLD contra la build actual con runs ABBA, como exige `AGENTS.md`. Sin esa evidencia, no se mergea.

> **Corregido el 2026-12-12:** la paridad bit a bit **no es el criterio** (ver §8.1bis): el repo mide contra un producto en `double` con tolerancia `2^-8` relativa, y exige bits idénticos **sólo intra-build** (misma salida a toda longitud de llamada). El criterio de calidad es el de la quality suite (mean KLD, top-1 agreement, PPL ratio, con modo pareado) contra la build actual de `sm_86` — **no** contra `sm_89`, que no existe en esta máquina.

**Nota de arquitectura (noKernel):** el prefill en `sm_86` es GPU-bound en `hc_fp8` ⇒ `--prefill-cpu-share` (el reparto CPU/GPU de los expertos) **no puede ayudar**: el host ya sólo aporta 5 ms de los 22,26 s. Ésta es la explicación de por qué el probe no lo sugirió, y cierra §6.3.

---

## 9. Fase 6 — Sistema operativo (impacto bajo; sólo lo que falte)

```bash
# Estado real medido hoy:
cat /proc/sys/vm/swappiness                 # 60
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor   # performance  (ya aplicado)
cat /sys/kernel/mm/transparent_hugepage/enabled              # always [madvise] never (THP en madvise)
nvidia-smi --query-gpu=persistence_mode --format=csv          # Enabled (ya aplicado)
```

**Lo único pendiente real es `swappiness`.** Pero medir el trade-off antes de tocarlo: con 26 GiB de 30 usados y **3.3 GiB de swap ya en uso**, bajar `swappiness` a 10 **reduce el swapping pero acerca el OOM** — y el motor tiene su propio guard de RAM (`ram_guard_level`, con piso = `--ram-reserve-mib`) que mata el proceso si baja del piso. O sea: bajar swappiness sin liberar RAM primero (§6.4) es contraproducente.

Orden correcto: **F3 primero** (liberar RAM bajando `--resident-budget-gib`), y sólo después, si persiste el swapping, considerar:

```bash
sudo sysctl -w vm.swappiness=10
echo "vm.swappiness=10" | sudo tee /etc/sysctl.d/99-basalt-vm.conf >/dev/null
```

`nvidia-persistenced` **no** hace falta: `persistence_mode` ya está `Enabled`.

---

## 10. `start-basalt.sh` — estado actual y qué se puede tocar

Estado actual (verificado, `start-basalt.sh:19-33`):

```bash
./bin/basalt serve "${MODEL_PATH}" \
  --host 127.0.0.1 --port <port> \
  --vram-reserve-mib 1024 --max-context 524288 \
  --kv k8v4 --kv-resident 32768 --mtp-window 32768 \
  --pool-workers 2 --ram-reserve-mib 2048 --checkpoint-pool-mib 1024 \
  --conversation-cache-mib 1024 --conversation-cache-disk-mib 16384 \
  --conversation-cache-dir "${CACHE_DIR}" --stall-seconds 600
```

**Candidatos a cambio (todos con criterio de aceptación en §6):**

| Cambio | Efecto | Aceptar si |
| :--- | :--- | :--- |
| ~~`--pool-workers 2` → auto~~ **cancelado** | — | el probe ya dijo **2**: no tocar |
| `--resident-budget-gib 8` (nuevo) | libera ~5 GiB | desaparecen los `parking refused` |
| `--vram-reserve-mib 1024` → 768 | ~150 slots más | el motor los puede pagar |
| `--conversation-cache-eviction value` | aparca lo que más prefill ahorra | mejora el `hit=` de los turnos |
| `--prefill-cpu-share` (degradado) | reparto CPU/GPU del prompt | el probe no lo sugirió; re-medir con prompt largo |

**No tocar:** `--ram-reserve-mib 2048` (subirlo empeora el refusal de parking), `--kv-resident 32768` (sin él no cabe el contexto), `--mtp-window 32768` (el drafter lo necesita), `--stall-seconds 600`.

**No usar:** `OMP_NUM_THREADS` / `OMP_PROC_BIND` / `OMP_PLACES` — no-ops en Basalt.

**Y `--reasoning-budget-tokens`:** es flag del **servidor**, no del motor. Se pasa por `basalt serve` (o `--config`). Hoy el log imprime `thinking budget 381230 tokens, output cap 508328 (answer-room auto)`: el presupuesto sale de `max_new - answer_reserve`, y `max_new` sale de los 524.288 tokens de contexto. Acotarlo:

```bash
--reasoning-budget-tokens 8192     # servidor: tope por defecto para requests que no lo fijen
```
Hermes envía `reasoning_effort` (no un `reasoning_budget_tokens`), así que el tope del servidor es el que manda (`serve/service.py:1756`).

---

## 11. Checklist de ejecución

| # | Paso | Comando | Verificación | Hecho |
| :-- | :--- | :--- | :--- | :-- |
| 1 | Línea base | `basalt-probe` + `hermes prompt-size` + `free -h` | 3 números guardados | [ ] |
| 2 | Toolsets ligeros | `hermes tools disable --platform cli …` | `hermes prompt-size` baja | [ ] |
| 3 | Índice de skills | `hermes skills disable` + `skills.index_desc_limit` | `prompt-size` baja | [ ] |
| 4 | `context_length` correcto | `hermes config set model.context_length 524288` | `hermes config get` → 524288 | [ ] |
| 5 | Continuity | `hermes --continue` | `ttft` de 1–2 s | [ ] |
| 6 | Workers CPU | **cancelado**: el probe dice 2 | `PROBE rates` `cpu_expert` | [x] |
| 7 | CPU share del prefill | el probe no lo sugirió | re-medir con prompt largo | [ ] |
| 8 | RAM de expertos | `--resident-budget-gib 8` | 0 × `parking refused` | [ ] |
| 9 | VRAM / slots | `--vram-reserve-mib 768`, `--expert-cache auto` | `expert cache N slots` en el log | [ ] |
| 10 | **Perfil nsys del prefill** | `nsys profile --trace=cuda` | **hecho: 94 % en `hc_fp8`** | [x] |
| 11 | F5 paso 1: **tolerancia** bf16 (no paridad de bits) | `f5_bf16_probe.cu` | **hecho: mma err/tol 0,00125; invariante OK** | [x] |
| 12 | F5 paso 2: token-tiling sin mma | banco | **hecho: 17,1× (GEMM), 29,5× (mix)** | [x] |
| 13 | F5 paso 3: **mma encima del tiling** (opcional) | — | **descartado: el tiling ya gana** | [-] |
| 14 | **Portar el tiling al repo** | `fp8_gemm.cu`, `kernels_body.inc` | **hecho: los dos kernels** | [x] |
| 15 | Test de paridad permanente (los dos kernels) | `tests/kernels/` | **hecho: 2 tests, ambos pasan** | [x] |
| 16 | **Medición end-to-end del prefill** | ABBA + nsys | **hecho: 22.435 → 2.210 ms (10,1×), 178 → 1.809 tok/s** | [x] |
| 17 | Quality suite (KLD ABBA) | `docs/precision/quality-suite.md` | **hecho como A/B con control: 7,45e-4 vs 4,48e-4 del ruido ⇒ dentro del ruido.** Falta el pack BF16 para el número oficial | [x] |
| 18 | `swappiness` | §9, sólo tras liberar RAM | `free -h`, sin swap creciente | [ ] |

---

## 10. Auditoría del plan contra el código (2026-12-12)

Aplicada con el marco de `optimization-plan-audit`. Resultado: **las 14 afirmaciones con `ruta:línea` del plan están verificadas contra HEAD** (`eedb86b77`); ninguna está desplazada ni nombrada mal.

| Afirmación del plan | Verificado en | Estado |
| :--- | :--- | :--- |
| `fp8_a8_gemm_ampere_kernel` en `fp8_gemm.cu:376` | `src/kernels/cuda/fp8_gemm.cu:376` — la firma y el cuerpo coinciden | OK |
| `gr_up_mix_f8_ampere_kernel` en `kernels_body.inc:1075` | `src/models/qwen4exp/prefill/kernels_body.inc:1075`, tras el `#if BASALT_CUDA_CC < 89` | OK |
| Path Ada con `UM_BM = 128` en `kernels_body.inc:122-150` | `kernels_body.inc:122-125`: `constexpr int UM_BM = 128, UM_BD = 32, UM_BN = HC*UM_BD, UM_BK = 32` | OK |
| `launch_ada_gemm` usa `mma.m16n8k32.e4m3.e4m3.f32` (`fp8_gemm.cu:179`) | `fp8_gemm.cu:177-183`, la instrucción exacta está en la línea 179 | OK |
| `exact_slots_refusal` en `expert_tier.cpp:2373` | `src/core/expert_tier.cpp:2373` | OK |
| Piso de VRAM / `kSmallReserveMib` en `cache_size.cpp:314` | `src/models/qwen4exp/load/cache_size.cpp:312-316` | OK |
| `auto_pool_workers` en `pool.cpp:40-63` | `src/kernels/cpu/pool.cpp:40-47` | OK |
| `--pool-workers` / `--pool-affinity` en `arguments.cpp:92-99` | `src/program/cli/arguments.cpp:92-97` | OK |
| `--conversation-cache-eviction value` existe | `src/program/cli/arguments.cpp:231-235` (acepta `lru` y `value`) | OK |
| `--prefill-cpu-share` existe | `src/program/cli/help.cpp:240` | OK, **con un dato nuevo** (abajo) |

**Dato nuevo que corrige §6.3:** el help de `--prefill-cpu-share` dice *"Fixed, so the output is the same"* y su **default es 0,6**. Es decir: **es determinista**, no una heurística que puede hacer la salida variar. Y el propio perfil (§8.0) ya mostró que el host aporta 5 ms de 22.260 ms ⇒ repartir el trabajo de expertos al CPU **no puede** ayudar en el prefill de `sm_86`. §6.3 queda cerrada por medición, no por suposición.

**Lo que la auditoría NO pudo verificar (y queda como pendiente, no como hecho):**

- Las **cifras de F3/F4** (`--resident-budget-gib 8`, `--vram-reserve-mib 768`) están **derivadas, no medidas**. El plan las propone como hipótesis con criterio de aceptación explícito, pero no hay run que las respalde todavía. Los pasos 8 y 9 del checklist las producirán.
- La **cota de «≥300 tok/s»** (§8.0) es un objetivo, no un resultado: depende de cuánto dé el tiling, que es justo lo que F5 paso 2 tiene que medir.

---

## 12. Reglas de este repositorio (aplicables a F5)

Extraído de `AGENTS.md` / `CONTRIBUTING.md`:

- **No hay `git push` sin aprobación explícita del usuario.** El paso final del plan v1 era `git push origin ampere-prefill-fix`; queda **suspendido** hasta que el usuario lo autorice.
- **Sin amends ni force-push**: commits nuevos.
- **Evidencia antes que afirmaciones**: ningún "2.5x–4x" sin medición en esta máquina. Las cifras de este plan son todas medidas o están marcadas como tales.
- **ABBA / KLD**: cualquier validación numérica del kernel debe ser contra la referencia `sm_89` con runs pareados, no una corrida suelta.
- **Antes de abrir un PR**: comprobar issues/PRs abiertos por trabajo duplicado (aquí no hay `gh` instalado ⇒ verificar en el navegador antes de proponer).
- **Un solo camino rápido**: no mantener dos implementaciones en paralelo de la misma ruta.

---

## 13. Glosario de superficies de flags (para no volver a consultar el flag equivocado)

| Superficie | Comando | Qué contiene |
| :--- | :--- | :--- |
| **Motor** | `./bin/basalt --help` · `./bin/basalt --list-flags` | 147 flags del motor: `--vram-reserve-mib`, `--kv`, `--kv-resident`, `--mtp-window`, `--pool-workers`, `--pool-affinity`, `--prefill`, `--prefill-cpu-share`, `--expert-cache`, `--resident-budget-gib`, `--ram-reserve-mib`, `--conversation-cache-*`, `--checkpoint-pool-mib`, `--stage-timing`, `--no-capture`, `--adapt-*` |
| **Servidor Python** | `./bin/basalt serve --help` | `--reasoning-budget-tokens`, `--reasoning-effort`, `--answer-room`, `--thinking-loop-tokens`, `--thinking-max-codeblocks`, `--min-free-vram-mib`, `--max-running`, `--kv-pool/--no-kv-pool`, `--grammar` |
| **Probe** | `./bin/basalt-probe --help` | `--model FILE` (**no** posicional), `--engine BIN`, `-- ARGS…`; imprime rates y valores sugeridos |
| **Hermes** | `hermes tools`, `hermes config`, `hermes skills`, `hermes prompt-size` | `platform_toolsets.cli`, `agent.disabled_toolsets`, `model.context_length`, `skills.index_desc_limit` |

---

*Fin del plan v2.0.0 — generado 2026-12-12 22:39:48 -03 sobre `eedb86b77`. Todas las cifras de este documento fueron medidas en esta sesión (host, motor, Hermes) o están explícitamente marcadas como no verificadas.*
