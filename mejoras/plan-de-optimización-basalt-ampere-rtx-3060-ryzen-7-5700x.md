# Guía Maestra de Optimización y Reconstrucción: Basalt-Ampere (`sm_86`) + Hermes TUI

**Equipo de referencia:** MSI MS-7C95 (`2.M0`) · AMD Ryzen 7 5700X (8C/16T) · 32 GiB DDR4 @ 3600 MT/s · NVIDIA RTX 3060 12 GB (`sm_86`) · Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic)  
**Ruta local:** `$HOME/Desarrollo/proyectos/basalt`  
**Modelo objetivo:** `Qwen4-35B-A3B-NVFP4.basalt` @ 524,288 tokens de contexto  
**Repositorio y rama:** `jRodCt/Basalt-Ampere` (`ampere-prefill-fix` · PR #3 hacia `dunkman/Basalt-Ampere`, rama base `ampere-sm86`)

---

## 1. Resumen Ejecutivo de Estado

Este documento consolida tanto las optimizaciones **ya verificadas y aplicadas** (útiles como guía de recuperación tras un formateo limpio o reinicio de BIOS) como las **pendientes de ejecución** para maximizar el throughput de prefill y reducir la latencia del primer turno en Hermes TUI.

| Fase | Componente | Estado Actual | Métrica / Impacto |
| :--- | :--- | :---: | :--- |
| **Fase 0** | BIOS / Hardware (MSI MS-7C95) | **Completado** | Re-Size BAR (`16384 MiB`), PCIe `16x`, XMP `3600 MT/s`, GPU `170.00 W` |
| **Fase 1A** | Gobernador CPU y HugePages en Ubuntu | **Completado** | `performance` (hasta `4.66 GHz`) y THP `[madvise]` |
| **Fase 1B** | Swappiness y Persistence Mode GPU | **Pendiente** | Evita paging prematuro (`swappiness=10`) y latencia inicial CUDA |
| **Fase 2** | Fork, Compilación `sm_86` y Parche PR #3 | **Completado** | Funcional (`pp=174 tok/s`, `tg=64.8–76.3 tok/s`) |
| **Fase 3** | Vectorización CUDA `FP8 -> BF16` + `__shared__` | **Pendiente** | Acelera prefill en `sm_86` (estimado 2.5x–4x en cómputo `hc_fp8`) |
| **Fase 4** | Afinidad CPU 8C y Flags `start-basalt.sh` | **Pendiente** | `OMP_PLACES=cores` (sin contención SMT) y ajuste de `thinking budget` |
| **Fase 5** | Perfil Ligero de Herramientas Hermes TUI | **Pendiente** | Reduce *system prompt* de `15,952` a `~3,500–4,500` tokens (~70 % menos TTFT inicial) |

---

## 2. Fase 0: Configuración de BIOS y Hardware (MSI MS-7C95 `2.M0`)

**Estado actual:** **Ya optimizado y verificado.** *(Conservar como referencia tras actualización de firmware o Clear CMOS).*

### Valores Verificados en el Equipo
* **Above 4G Decoding & Re-Size BAR Support:** Activado (`BAR1 Memory Usage Total: 16384 MiB`, `Link Width: 16x`). Permite mapear toda la VRAM de la RTX 3060 para transferencias DMA directas de expertos MoE desde RAM.
* **Perfil A-XMP / DOCP de Memoria RAM:** Activado (`2 x 16 GiB DDR4 @ 3600 MT/s` en doble canal).
* **Techo de Potencia GPU:** `170.00 W` (límite máximo nominal de fábrica).

### Pasos de Restauración en BIOS (Post-Reset CMOS)
1. Reiniciar el equipo y pulsar `Supr` (`Del`) para entrar a **MSI Click BIOS 5**.
2. Pulsar `F7` (Modo Avanzado) y navegar a **Settings $\rightarrow$ Advanced $\rightarrow$ PCIe/PCI Subsystem Settings**:
   * `Above 4G memory/Crypto Currency mining`: **Enabled**
   * `Re-Size BAR Support`: **Auto / Enabled**
3. Ir a **OC (Overclocking)**:
   * `A-XMP`: **Profile 1** (perfil **DDR4-3600 MHz**).
4. Pulsar `F10` para guardar y reiniciar.

### Script de Auditoría de Hardware (`scripts/check-hw.sh`)
```bash
#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. RESIZABLE BAR & PCIe x16 ==="
nvidia-smi -q | grep -E "BAR1 Memory Usage|Total|Link Width" -A 2 | head -n 10

echo -e "\n=== 2. FRECUENCIA REAL RAM DDR4 ==="
sudo dmidecode -t memory | grep -E "Size:|Configured Memory Speed:" | grep -v "No Module\|Unknown"

echo -e "\n=== 3. GOBERNADOR CPU, HUGEPAGES Y SWAP ==="
echo "Governor:   $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "THP:        $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
echo "Swappiness: $(cat /proc/sys/vm/swappiness)"

echo -e "\n=== 4. PERSISTENCE MODE Y LÍMITE DE POTENCIA GPU ==="
nvidia-smi -q -d POWER | grep -E "Persistence Mode|Current Power Limit"
```

---

## 3. Fase 1: Preparación del Sistema Operativo (Ubuntu 26.04.1 LTS)

**Estado actual:**
* **1A (Completado):** Gobernador de CPU en `performance` (boost hasta `4665 MHz`) y `transparent_hugepage` en `[madvise]`.
* **1B (Pendiente):** Reducir `vm.swappiness` de `60` a `10` y activar `nvidia-persistenced` / `Persistence Mode`.

### Script Maestro Post-Formateo / Afinación SO (`scripts/setup-ubuntu-host.sh`)
```bash
#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Instalando dependencias de compilación CUDA/C++ y monitoreo..."
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git curl \
  linux-tools-common "linux-tools-$(uname -r)"

echo "[2/4] Asegurando gobernador de CPU en performance..."
if command -v cpupower >/dev/null 2>&1; then
  sudo cpupower frequency-set -g performance || true
fi

echo "[3/4] Configurando vm.swappiness=10 y Transparent HugePages en madvise..."
sudo sysctl -w vm.swappiness=10
echo "vm.swappiness=10" | sudo tee /etc/sysctl.d/99-basalt-vm.conf > /dev/null
if [ -f /sys/kernel/mm/transparent_hugepage/enabled ]; then
  echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled > /dev/null
fi

echo "[4/4] Habilitando NVIDIA Persistence Mode..."
if systemctl list-unit-files | grep -q "nvidia-persistenced.service"; then
  sudo systemctl enable --now nvidia-persistenced.service
else
  sudo nvidia-smi -pm 1
fi

echo "=== Verificación final ==="
echo "  swappiness = $(cat /proc/sys/vm/swappiness)"
echo "  governor   = $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
nvidia-smi -q -d POWER | grep "Persistence Mode" || true
```

---

## 4. Fase 2: Reconstrucción del Repositorio y Compilación Base (`sm_86`)

**Estado actual:** **Ya implementado y funcional** (commit `eedb86b77` en `ampere-prefill-fix`, PR #3 abierto). *(Conservar para reinstalación limpia).*

### Métricas Base Registradas
* **Cold start (`pp=15952/0c`):** `91.8 s` (`174 tok/s`, `ttft=91.9 s`).
* **Turnos con caché KV (`pp=266/0c`):** `1.9 s` (`tg=64.8 – 76.3 tok/s`, `hit=79.5%–86.0%`, `pcie=0.0%`).

### Script de Clonado y Compilación (`scripts/rebuild-basalt.sh`)
```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$HOME/Desarrollo/proyectos/basalt"
mkdir -p "$(dirname "${PROJECT_DIR}")"

if [ ! -d "${PROJECT_DIR}" ]; then
  git clone -b ampere-prefill-fix [https://github.com/jRodCt/Basalt-Ampere.git](https://github.com/jRodCt/Basalt-Ampere.git) "${PROJECT_DIR}"
fi

cd "${PROJECT_DIR}"
git remote add upstream [https://github.com/dunkman/Basalt-Ampere.git](https://github.com/dunkman/Basalt-Ampere.git) 2>/dev/null || true

# Aislar archivos locales de configuración del control de versiones
mkdir -p .git/info
for f in start-basalt.sh basalt_config.json; do
  grep -qxF "$f" .git/info/exclude 2>/dev/null || echo "$f" >> .git/info/exclude
done

# Compilar nativamente para arquitectura Ampere sm_86 (RTX 3060)
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j "$(nproc)"
```

---

## 5. Fase 3: Perfilado GPU y Vectorización de Kernels CUDA (`sm_86`)

**Estado actual:** **Pendiente.**  
**Diagnóstico técnico verificado:** `fp8_a8_gemm_ampere_kernel` (`src/kernels/cuda/fp8_gemm.cu:376`) y `gr_up_mix_f8_ampere_kernel` (`src/models/qwen4exp/prefill/kernels_body.inc:1075`) operan hoy sin memoria compartida (`0` bytes dinámicos) ni Tensor Cores, leyendo cada elemento FP8 de forma escalar.

### Paso 3.1: Perfilado de Distribución de Tiempo en GPU (`nsys`)
Antes de reescribir los kernels, ejecuta una pasada con Nsight Systems para medir qué porcentaje exacto del tiempo total de prefill consumen estos dos kernels frente a las transferencias PCIe (`cudaMemcpyAsync`):

```bash
cd $HOME/Desarrollo/proyectos/basalt

nsys profile --stats=true --force-overwrite=true -o /tmp/basalt_prefill \
  ./bin/basalt-probe ./models/Qwen4-35B-A3B-NVFP4.basalt \
  --vram-reserve-mib 1024 --kv k8v4
```

### Paso 3.2: Estrategia de Optimización en Código CUDA (`sm_86`)
1. **`src/kernels/cuda/fp8_gemm.cu` (`fp8_a8_gemm_ampere_kernel`):**
   * **Tiling en Memoria Compartida (`__shared__`):** Cargar bloques de la matriz de activaciones `X` en `__shared__` para reutilizarlos entre múltiples columnas de salida dentro del bloque de hilos, reduciendo lecturas repetidas a VRAM.
   * **Aceleración con Tensor Cores `sm_86` (`mma.sync`):** Convertir pares de bytes FP8 (`E4M3`) a `bf16` / `half2` y ejecutar multiplicaciones matriciales de bloque mediante `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (instrucción soportada nativamente en Ampere y ya utilizada en `kernels_body.inc:141`).
2. **`src/models/qwen4exp/prefill/kernels_body.inc` (`gr_up_mix_f8_ampere_kernel`):**
   * Precargar los 4 streams (`HC = 4`) del vector `lq` (`256` elementos E4M3) en memoria compartida por bloque, evitando 4 lecturas globales por cada columna `d`.

### Paso 3.3: Compilación, Validación Numérica y Actualización del PR #3
```bash
cd $HOME/Desarrollo/proyectos/basalt

# 1. Recompilar
cmake --build build -j "$(nproc)"

# 2. Verificar que pasa basalt-probe sin NaN y medir mejora en tok/s
./bin/basalt-probe ./models/Qwen4-35B-A3B-NVFP4.basalt \
  --vram-reserve-mib 1024 --kv k8v4

# 3. Publicar mejora en la rama del PR #3
git add src/kernels/cuda/fp8_gemm.cu src/models/qwen4exp/prefill/kernels_body.inc
git commit -m "perf(cuda): vectorize sm_86 hc_fp8 prefill kernels with shared memory"
git push origin ampere-prefill-fix
```

---

## 6. Fase 4: Calibración de `start-basalt.sh` y Afinidad CPU (Ryzen 7 5700X)

**Estado actual:** **Pendiente.**  
**Objetivos:**
* Fijar afinidad OpenMP estrictamente a los **8 núcleos físicos Zen 3** (`OMP_PLACES=cores`) para evitar contención de caché L3 (32 MB) y unidades AVX2 entre hilos SMT cuando se ejecutan expertos en RAM.
* Reducir `--vram-reserve-mib` de `1024` a `768` para alojar ~150 slots adicionales de expertos en la RTX 3060.
* Acotar el presupuesto de razonamiento (`thinking budget`, actualmente en `381,230` tokens) si el flag está disponible.

### Paso 4.1: Verificar flags soportados en `basalt serve`
```bash
cd $HOME/Desarrollo/proyectos/basalt
./bin/basalt serve --help | grep -E "thinking|chunk|vram|kv|context|cache|threads"
```

### Paso 4.2: Script de Arranque Optimizado (`start-basalt.sh`)
```bash
#!/usr/bin/env bash
set -euo pipefail

cd $HOME/Desarrollo/proyectos/basalt

# Afinidad estricta a los 8 núcleos físicos del Ryzen 7 5700X (evita contención SMT en AVX2)
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Caché persistente de conversaciones en SSD NVMe
CACHE_DIR="${HOME}/.cache/basalt-conv"
mkdir -p "${CACHE_DIR}"

exec ./bin/basalt serve ./models/Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 \
  --port <port> \
  --max-context 524288 \
  --kv k8v4 \
  --kv-resident 32768 \
  --vram-reserve-mib 768 \
  --conversation-cache-dir "${CACHE_DIR}" \
  --conversation-cache-disk-mib 16384
```
*(Nota: Si el paso 4.1 confirma el flag `--thinking-budget`, añade `--thinking-budget 8192` o `16384` antes de la última línea).*

---

## 7. Fase 5: Optimización de Hermes TUI y Prefix Caching (Desarrollo Full-Stack)

**Estado actual:** **Pendiente (Mayor impacto inmediato en el primer turno).**  
**Problema diagnosticado:** En una sesión nueva, Hermes TUI inyecta **15,952 tokens** de definiciones de herramientas y skills antes del mensaje del usuario, provocando un *cold start* de ~91.8 s.

### 7.1. Perfil Ligero de Herramientas en `~/.hermes/config.yaml`
Limitar los *toolsets* habilitados en sesiones de desarrollo local a los estrictamente necesarios (`file`, `terminal`, `search`) reduce el *system prompt* base de ~16,000 tokens a **~3,500–4,500 tokens**:

```yaml
model:
  provider: custom
  base_url: [http://127.0.0.1:<port>/v1](http://127.0.0.1:<port>/v1)
  api_key: local
  name: Qwen4-35B-A3B-NVFP4

toolsets:
  enabled:
    - file
    - terminal
    - search
```

### 7.2. Estrategia de Sesión Persistente y Contexto Anclado (`AGENTS.md`)
1. **Reutilización continua de sesión:** Abre siempre la sesión existente en el directorio del proyecto para reutilizar la caché KV (`ttft ~1.9 s` en lugar de `91.9 s`):
   ```bash
   hermes --continue
   ```
2. **Estructura inmutable al inicio del contexto (`AGENTS.md`):** Coloca en la raíz de tus proyectos un archivo `AGENTS.md` con:
   * Diagramas de arquitectura y entidad-relación en **Mermaid**.
   * Esquema **PostgreSQL** (`DDL` / migraciones) y `docker-compose.yml`.
   * Convenciones de arquitectura **Spring Boot** y **Angular**.
   Al permanecer estático al inicio del historial, Basalt conserva todo el prefijo en caché KV (`hit > 80%`, `pcie=0.0%`) y solo procesa los deltas de cada nueva consulta.

---

## 8. Checklist Rápido de Ejecución Inmediata

1. [x] Verificar BIOS (Re-Size BAR `16 GiB`, XMP `3600 MT/s`) y gobernador CPU (`performance`).
2. [x] Publicar parche base `sm_86` en `ampere-prefill-fix` (PR #3).
3. [ ] Ejecutar `scripts/setup-ubuntu-host.sh` (`vm.swappiness=10` y `nvidia-persistenced`).
4. [ ] Reducir *toolsets* en `~/.hermes/config.yaml` y usar `hermes --continue`.
5. [ ] Actualizar `start-basalt.sh` con `OMP_PLACES=cores` (8 hilos físicos) y `--vram-reserve-mib 768`.
6. [ ] Perfilar con `nsys` y vectorizar `fp8_a8_gemm_ampere_kernel` / `gr_up_mix_f8_ampere_kernel` (`FP8 -> BF16` + `__shared__`).
```

¿Quieres que ejecutemos ahora los pasos pendientes inmediatos (**Fase 1B** en Ubuntu + revisión de `./bin/basalt serve --help` de la **Fase 4.1**)?