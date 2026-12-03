# Relatório AP3: Convolução 2D com MPI e MPI + OpenMP

## 1. Problema resolvido e código-base

### 1.1 Problema

O problema é o mesmo da AP1 e da AP2: um filtro de convolução 2D (stencil) 3×3 sobre uma matriz N×N de
`float`. A máscara é um blur gaussiano:

```
            | 1 2 1 |
K = 1/16 ×  | 2 4 2 |
            | 1 2 1 |
```

Cada ponto interno da saída é a soma ponderada dos 9 vizinhos da entrada (9 multiplicações e 8 somas,
17 FLOP). Só os pontos internos são calculados (`1 ≤ r, c ≤ N-2`). Maiores detalhes no relatório da AP1.

### 1.2 Versão escolhida da AP2

A base é a versão paralela da AP2 (`parallel/`, binário `parallel_omp`): `#pragma omp parallel for
schedule(runtime)` nas linhas e `#pragma omp simd aligned(input, output: 32)` nas colunas. É o kernel
`simd_aligned` da AP1 (a melhor versão da AP1) com threads. Esta versão foi paralelizada com MPI e com
MPI + OpenMP.

| N | `simd_aligned` (AP1, 1 thread) | Melhor OpenMP (AP2) |
|---|---:|---:|
| 1024 | 0,228 ms | 0,065 ms (T = 12, `dynamic,16`) |
| 2048 | 1,414 ms | 0,530 ms (T = 13, `static`) |
| 4096 | 6,680 ms | 3,286 ms (T = 8, `guided`) |

### 1.3 Finalidade do código

O código foi criado para este trabalho. A finalidade é ter um kernel pequeno, com acesso regular à
memória, para isolar o efeito de cada otimização. Na AP3, o objetivo é medir:

1. o ganho de desempenho com processos MPI e com processos × threads (speedup, eficiência, escalabilidade
   forte e fraca);
2. o custo da comunicação, em tempo e em energia;
3. o efeito da arquitetura híbrida (P-cores, Hyper-Threading e E-cores) na divisão do trabalho entre
   processos.

O mesmo tipo de kernel aparece em processamento de imagens (blur, detecção de bordas) e em simulações
com diferenças finitas (equação do calor, Jacobi).

**Dados de entrada.** Tamanhos N = 1024, 2048 e 4096. A matriz é gerada no próprio programa (rank 0) com
valores aleatórios entre 0 e 255 e semente fixa (`srand(42)`). Assim, todas as execuções usam a mesma
entrada.

## 2. Estrutura do projeto

Código-fonte: <https://github.com/lucaomsilva/conv2D>

### 2.1 Módulo `hybrid/`

A AP3 adiciona o módulo `hybrid/`, com a mesma estrutura dos módulos da AP1 e da AP2. As versões de
referência continuam nos módulos `baseline/`, `vectorize/` e `parallel/`.

| Módulo | Papel na AP3 | Binário | Linha de comando |
|---|---|---|---|
| `baseline/` | Sequencial (referência do speedup) | `baseline_no_o3` | `<N> 0` |
| `vectorize/` | Melhor versão da AP1 (1 thread) | `simd_aligned` | `<N>` |
| `parallel/` | OpenMP da AP2 | `parallel_omp` | `<N> <threads>` |
| `hybrid/` | MPI puro | `mpi_pure` | `mpiexec -n <P> … <N>` |
| `hybrid/` | MPI + OpenMP | `hybrid_mpi_omp` | `mpiexec -n <P> … <N> <threads>` |
| `hybrid/` | Modo full (seção 5.3) | `mpi_pure_full`, `hybrid_mpi_omp_full` | igual às duas linhas acima |

Linha de comando completa: `mpiexec -n <P> [scripts/pin_rank.sh <T> <ordem das CPUs> --] bin/<binário> <N> [T]`.

```
hybrid/
├── Makefile                  # build, test (mpiexec -n 1..4), run, asm, format, clean
├── src/
│   ├── conv/conv2d.c         # conv2d_rows: kernel da AP2 aplicado a uma faixa de linhas
│   ├── conv/conv2d.h         # protótipo e máscaras 3×3
│   ├── dist/dist.c           # topologia cartesiana, Scatterv/Gatherv, troca de halo, divisão das linhas
│   ├── dist/dist.h           # dist_t: vizinhos e linhas de cada processo
│   └── main.c                # driver: dados, calibração, medição (tempo, RAPL, perf), JSON
├── tests/test_conv.c         # corretude: P × T × N × passos × divisão
└── scripts/
    ├── hybrid_mpi.sh         # experimentos (reference, mpi, hybrid, full, divisão ponderada)
    ├── pin_rank.sh           # fixa cada processo e as suas threads em CPUs; perf stat por processo
    └── profile_metrics.py    # mpiexec + FIFOs do perf + ROW_WEIGHTS, CSV
```

Um único fonte gera os quatro binários do módulo, com flags e macros diferentes (seção 5).

O binário (rank 0) imprime uma linha JSON com os campos da AP1 e campos novos:

```
JSON_METRICS:{"kernel_time_s": ..., "reps": ..., "total_time_s": ..., "energy_j": ...,
              "ranks": 16, "threads": 1, "mode": "halo", "weighted": 0,
              "comm_max_s": ..., "comm_avg_s": ..., "compute_max_s": ..., "compute_min_s": ...,
              "scatter_time_s": ..., "gather_time_s": ...,
              "rank_rows": [64, 64, ...], "rank_compute_s": [..., ...]}
```

| Campo | Conteúdo |
|---|---|
| `ranks`, `threads` | P e T |
| `mode` | `halo` (principal) ou `full` (`-DCOMM_FULL`) |
| `weighted` | 1 quando a divisão é ponderada (`ROW_WEIGHTS`) |
| `comm_max_s`, `comm_avg_s` | Tempo nas chamadas MPI do passo: maior processo e média |
| `compute_max_s`, `compute_min_s` | Tempo de cálculo do passo: processo mais lento e mais rápido |
| `scatter_time_s`, `gather_time_s` | Uma chamada de `MPI_Scatterv` / `MPI_Gatherv`, medida fora do laço |
| `rank_rows`, `rank_compute_s` | Linhas e tempo de cálculo de cada processo (base dos pesos) |

### 2.2 Fluxo de dados

```
hybrid/scripts/hybrid_mpi.sh        ativa o perfil "Desempenho" (tuned), laço sobre experimentos × N × P × T
        │
        ▼
profile_metrics.py                  10 execuções: espera ≤ 60 °C → cria FIFOs ctl.<r>/ack.<r> → mpiexec -n P
        │                           (divisão ponderada: ROW_WEIGHTS calculado do CSV da divisão igual)
        ▼
pin_rank.sh (um por processo)       taskset + OMP_PLACES → perf stat do processo → binário
        │
        ▼
profile_metrics.py                  lê JSON_METRICS (rank 0) e os arquivos perf.<r>; soma os processos e
        │                           divide por reps
        ▼
docs/data/hybrid/*.csv              um CSV por configuração (174), com listas rank_* por processo
        │
        ▼
scripts/compile_data.py             summary.csv (mediana; também a mediana de cada valor rank_*)
        │
        ▼
scripts/analysis/                   ap3_compare.py → resume.md; ap3_plots.py → figures/
```

## 3. Equipamento e ferramentas

| Item | Valor |
|---|---|
| CPU | Intel Core i5-12500H (Alder Lake, híbrida) |
| Núcleos | 4 P-cores com HT (CPUs 0–7; pares 0/1, 2/3, 4/5, 6/7) + 8 E-cores sem HT (CPUs 8–15) = 16 CPUs lógicas |
| Frequência máxima | 4,5 GHz (P-core), 3,3 GHz (E-core) |
| Cache L1d | 48 KiB por P-core (32 KiB por E-core) |
| Cache L2 | 1,25 MiB por P-core (2 MiB compartilhado por grupo de 4 E-cores) |
| Cache L3 (LLC) | 18 MiB compartilhado |
| Memória | 15 GiB |
| Nós | 1 notebook: 1 nó, 1 soquete, sem NUMA |
| Instruções vetoriais | AVX2, FMA. **Sem AVX-512** |
| Sistema | Fedora 43, kernel Linux 7.0.12 |
| Perfil de energia | `tuned` `throughput-performance`: governor `performance`, EPP `performance`, ACPI `platform_profile` = `performance` |
| Compilador e OpenMP | gcc 15.2.1, runtime libgomp (`-fopenmp`) |
| MPI | MPICH 4.2.2 (pacote do Fedora). Em um nó, as mensagens passam por memória compartilhada |
| Contadores | `perf` 7.2.9 (`perf stat`, um por processo) |
| Energia | Intel RAPL pela interface powercap (`/sys/class/powercap/intel-rapl:0/energy_uj`, domínio *package*) |

**Tamanho dos dados × cache L3.** Entrada + saída ocupam 8 MiB (N = 1024), 32 MiB (N = 2048) e 128 MiB
(N = 4096). Só N = 1024 cabe na L3 de 18 MiB. Esse fato explica boa parte dos resultados (seção 8.3).

**Por que MPICH.** O MPICH está no repositório do Fedora (fácil de reproduzir) e roda como root sem flags
extras (necessário para ler o RAPL). OpenMPI e Intel MPI não foram usados. Em um nó só, a biblioteca pesa
pouco no resultado, porque o cálculo domina o tempo no modo principal.

## 4. Metodologia de medição

### 4.1 Ferramentas e eventos

| Ferramenta | Uso |
|---|---|
| `perf stat` | Um `perf stat` por processo, ligado e desligado pelo próprio processo. `cycles`, `instructions` e misses de cache, somados nos P-cores (`cpu_core`) e nos E-cores (`cpu_atom`). O total é a soma dos processos. |
| RAPL (powercap) | Energia do pacote da CPU (todos os núcleos, L3, controlador de memória), lida pelo rank 0. Em um nó, o pacote já inclui todos os processos. |
| `MPI_Wtime` | Tempo do laço medido, tempo de comunicação e tempo de cálculo de cada processo. |

Os eventos são os mesmos da AP2, com a mesma definição nos dois tipos de núcleo:

| Métrica | P-core (`cpu_core`) | E-core (`cpu_atom`) |
|---|---|---|
| Misses L1 | `mem_load_retired.l1_miss` | `mem_load_uops_retired.l1_miss` |
| Misses L2 | `l2_request.miss` | `l2_request.miss` |
| Misses L3 | `longest_lat_cache.miss` | `longest_lat_cache.miss` |

Consequência: os misses da AP3 podem ser comparados com os da AP2, mas não com os da AP1.

**Por que um `perf` por processo.** Com um `perf` só em volta do `mpiexec`, os contadores somam todos os
processos e não mostram o desequilíbrio. Com um `perf` por processo, cada processo tem os seus misses, e o
total continua disponível (soma).

### 4.2 Processos, threads e posicionamento

A máquina tem **16 CPUs lógicas**. Todas as configurações usam P × T ≤ 16 (núcleos = P × T).

Sem posicionamento, threads de processos diferentes podem cair no mesmo núcleo. Por isso, o
`pin_rank.sh` roda antes de cada processo:

| Item | O que faz |
|---|---|
| `taskset` | Fixa o processo r nas CPUs `ordem[r·T … r·T+T-1]`. |
| `OMP_PLACES` | Um place por CPU do processo, na mesma ordem. |
| `OMP_PROC_BIND` | `close`: a thread i fica no place i e não migra. |
| `OMP_SCHEDULE` | `static`. O padrão da libgomp para `schedule(runtime)` é `dynamic,1`. |

A ordem é a melhor da AP2 (`p-ht-e`): CPUs **2, 4, 6, 0** (um processo ou thread por P-core) →
**3, 5, 7, 1** (segundo thread HT) → **8 … 15** (E-cores). Com isso, cada configuração usa estas CPUs:

| P × T | CPUs | Núcleos usados |
|---|---|---|
| 1×1 … 4×1 | 2, 4, 6, 0 | Só P-cores, um processo por núcleo |
| 5×1 … 8×1 | + 3, 5, 7, 1 | + segundo thread HT (o 5º processo divide o núcleo do processo 0) |
| 9×1 … 16×1 | + 8 … 15 | + E-cores |
| 1×4, 2×2 | 2, 4, 6, 0 | Só P-cores |
| 1×8, 2×4, 4×2 | 0–7 | P-cores com HT |
| 1×16, 2×8, 4×4, 8×2 | 0–15 | Todas as CPUs |

Com 16 núcleos, o tipo de núcleo muda por processo. Exemplos: em 4×4, os processos 0 e 1 ficam nos
P-cores (com HT) e os processos 2 e 3 nos E-cores. Em 2×8, o processo 0 fica nos P-cores e o processo 1
nos E-cores. Em 8×2, os processos 0–3 ficam nos P-cores e os processos 4–7 nos E-cores.

### 4.3 Experimentos

| Experimento | Configuração | P × T | Configurações |
|---|---|---|---:|
| `reference` | `baseline_no_o3` e `simd_aligned` (CPU 2); `parallel_omp` (`p-ht-e`, `static`) | 1; T = 1, 2, 4, 8, 16 | 21 |
| `mpi` | `mpi_pure`, divisão igual | P = 1 … 16, T = 1 | 48 |
| `hybrid` | `hybrid_mpi_omp`, divisão igual | 1×4, 2×2, 1×8, 2×4, 4×2, 1×16, 2×8, 4×4, 8×2 | 27 |
| `weighted` | `mpi_pure` e `hybrid_mpi_omp`, divisão ponderada | Toda configuração de `mpi` e `hybrid` com P ≥ 2 (15 + 6) | 63 |
| `full` | `mpi_pure_full` (16×1), `hybrid_mpi_omp_full` (outras) | 16×1, 8×2, 4×4, 2×8, 1×16 | 15 |
| **Total** | 3 tamanhos × 10 execuções cada | | **174** |

- **`reference`.** O sequencial, o `simd_aligned` e o OpenMP foram medidos de novo na mesma sessão. Assim,
  a comparação usa as mesmas condições (perfil de energia, temperatura, versão do sistema). Só
  T = 1, 2, 4, 8, 16: a curva completa do OpenMP está na AP2.
- **`mpi`.** P = 1 … 16 de um em um. Assim, o gráfico mostra onde entra cada tipo de núcleo (5º processo
  no HT, 9º processo no E-core).
- **`hybrid`.** P × T = 4, 8 e 16 são as fronteiras da ordem `p-ht-e`: só P-cores, + HT, + E-cores. Em
  cada fronteira há 1×T (só OpenMP dentro de um processo), P×1 (no experimento `mpi`) e as divisões
  intermediárias.
- **`weighted`.** Roda logo depois da divisão igual da mesma configuração. O `profile_metrics.py` lê o
  CSV da divisão igual (`--weights-from`), calcula o peso de cada processo e passa os pesos ao binário
  pela variável `ROW_WEIGHTS=w0,w1,…`.
- **`full`.** Só com 16 núcleos: é o caso de maior custo de comunicação.

**Divisão igual × ponderada.**

| Divisão | Linhas por processo |
|---|---|
| Igual | N ÷ P; o resto vai para os primeiros processos |
| Ponderada | Proporcional ao peso w_p = 1 ÷ mediana do tempo de cálculo do processo p na divisão igual |

Motivo: um processo em E-core, ou que divide um núcleo físico com outro processo (HT), calcula mais
devagar. Com divisão igual, os outros esperam por ele na troca de halo. Exemplo (16×1, N = 4096): os
processos em P-core recebem 283 linhas e os processos em E-core 229, contra 256 na divisão igual.

Variáveis para uma execução menor: `EXPERIMENTS`, `SIZES`, `RANKS`, `HYBRID`, `FULL`, `OMP_THREADS`,
`WEIGHTED`, `RUNS` (seção 11).

### 4.4 Como cada execução é medida

O método é o mesmo da AP1 e da AP2. A unidade medida é um **passo**: uma convolução da imagem inteira,
distribuída entre os processos (seção 5.3).

```
[ MPI_Init | Scatterv | 1 passo sem medição | calibração | PASSO × reps | Scatterv/Gatherv | fim ]
                                                         ▲              ▲
               Barrier, perf liga, RAPL, Barrier, relógio┘              └ Barrier, relógio, RAPL, perf desliga
```

1. **Passo sem medição.** Ele paga os page faults, cria as conexões MPI e o pool de threads do OpenMP.
2. **Calibração.** Todos os processos medem um passo. `MPI_Allreduce` (MAX) escolhe o tempo do processo
   mais lento, e `reps = 1 s ÷ tempo de 1 passo + 1`. Assim, todos os processos fazem o mesmo número de
   passos.
3. **Laço medido de ≈ 1 s.** O RAPL atualiza a cada ≈ 1 ms, então um passo curto (≈ 0,05 ms) não pode ser
   medido sozinho.
4. **Contadores só no laço.** Cada processo roda dentro do seu `perf stat -D -1 --control fifo:...`, com
   uma FIFO de controle por processo (`ctl.<r>`, `ack.<r>`). Cada processo liga e desliga o seu `perf`.
5. **Tempo.** Tempo do laço no rank 0, entre as duas barreiras (= processo mais lento), ÷ `reps`.
6. **Comunicação e cálculo por processo.** Cada processo soma o tempo dentro das chamadas MPI e o tempo
   de cálculo. `MPI_Reduce` (MAX, MIN, SUM) e `MPI_Gather` levam esses valores ao rank 0. O tempo de
   comunicação inclui a espera por um vizinho mais lento, então ele também mede o desequilíbrio de carga.
7. **Distribuição medida à parte.** Depois do laço, `MPI_Scatterv` e `MPI_Gatherv` são medidos (média de
   5 chamadas, processo mais lento). Eles não entram no tempo do modo halo.
8. **Valores por passo.** Energia e contadores são divididos por `reps`.
9. **Mesma temperatura inicial.** O script espera o sensor `x86_pkg_temp` ficar ≤ 60 °C antes de cada
   execução.
10. **Perfil de energia fixo.** O script ativa o perfil `throughput-performance` do `tuned` e restaura o
    perfil anterior no fim, também com Ctrl+C.
11. **Repetições.** 10 execuções (`mpiexec` separados) por configuração. As tabelas usam a **mediana**.

### 4.5 Fórmulas (por passo)

- MFLOPS = (N − 2)² × 17 ÷ (10⁶ × tempo)
- Potência (W) = energia do laço ÷ tempo do laço
- Energia (J) = energia do laço ÷ reps
- Eficiência energética = MFLOPS ÷ W (MFLOPS/W = milhões de FLOP por joule)
- Núcleos = P × T
- **Speedup sequencial** = T(`baseline_no_o3`, linha, mesma sessão) ÷ T
- **Speedup AP1** S = T(`simd_aligned`, mesma sessão) ÷ T
- **Eficiência paralela** E = S ÷ núcleos
- **Speedup sobre o OpenMP** = T(OpenMP da AP2, mesmo número de núcleos) ÷ T
- **Comunicação (%)** = tempo de comunicação do processo com mais comunicação ÷ tempo
- **Desequilíbrio** = tempo de cálculo do processo mais lento ÷ tempo do processo mais rápido (1,0 = todos
  iguais)
- **Eficiência fraca** = T(N = 1024, P = 1) ÷ T(N, P), com N² ÷ P = 1024² pixels por processo

O speedup usa o `simd_aligned` como base, e não T(P = 1) como na AP2. Os dois valores são quase iguais
(`mpi_pure` com 1 processo: 0,233 × 0,229 ms em N = 1024), e assim MPI, OpenMP e híbrido usam a mesma
base.

### 4.6 Qualidade dos dados

| Verificação | Resultado |
|---|---|
| Configurações | 174, cada uma com 10 execuções válidas (1740 execuções) |
| Energia e contadores | Nenhuma leitura com valor 0 |
| Temperatura inicial | 40–60 °C; nenhuma execução começou acima de 60 °C |
| Potência (mediana) | 28,8–99,4 W |
| Variação do tempo (desvio ÷ média) | mediana 1,8 %; 90 % das configurações ≤ 9,8 % |
| Média × mediana | mediana das diferenças 0,4 % |
| `mpi_pure` 1 processo × `simd_aligned` | 0,233 × 0,229 ms (N = 1024); 6,735 × 6,724 ms (N = 4096): o MPI com 1 processo não tem custo |

Anomalias:
- A variação é maior que na AP2 (90 % ≤ 9,8 %, contra 5,3 %). As configurações com variação acima de 5 %
  são quase todas `mpi_pure` com N = 1024 (28 de 45). Nelas, um passo leva ≈ 0,05 ms, e uma pausa curta
  de um processo atrasa os vizinhos.
- N = 1024, `mpi_pure`, P = 15: uma execução levou 2,1× a mediana. P = 11: uma execução levou 1,7× a
  mediana, e a média ficou 20 % acima da mediana. A mediana não é afetada.
- Por isso, diferenças de tempo menores que ≈ 5 % com N = 1024 são tratadas como empate.

## 5. Estratégia de paralelização, pragmas e alterações em relação à AP1 e à AP2

### 5.1 Versões

| Versão | Módulo | Flags | Alteração |
|---|---|---|---|
| Base (AP1) | `vectorize` | `-O3 -mavx2 -mfma -fopenmp-simd -DMODE_ALIGNED` | `omp simd aligned` + `__restrict__` + `aligned_alloc(32)` |
| OpenMP (AP2) | `parallel` | `-O3 -mavx2 -mfma -fopenmp` | + `omp parallel for schedule(runtime) firstprivate(k)` no laço `r` |
| MPI puro (AP3) | `hybrid` | `mpicc -O3 -mavx2 -mfma -fopenmp-simd` | Kernel da AP2 em uma faixa de linhas + distribuição MPI. Sem threads: o `parallel for` é ignorado, o `omp simd` continua |
| MPI + OpenMP (AP3) | `hybrid` | `mpicc -O3 -mavx2 -mfma -fopenmp` | O mesmo fonte, com threads + `MPI_Init_thread(MPI_THREAD_FUNNELED)` |
| Modo full (AP3) | `hybrid` | + `-DCOMM_FULL` | `Scatterv` + `Gatherv` em todo passo |

O kernel muda só nos limites do laço `r`. Cada processo calcula as suas linhas `r0 … r1-1`:

```diff
-void conv2d(const float *__restrict__ input, float *__restrict__ output, int N,
-            const float kernel[3][3]) {
+void conv2d_rows(const float *__restrict__ input, float *__restrict__ output,
+                 int N, int r0, int r1, const float kernel[3][3]) {
     float k[3][3];                       // cópia local dos coeficientes (AP2)
     ...
 #pragma omp parallel for schedule(runtime) firstprivate(k)
-    for (int r = 1; r < N - 1; r++) {
+    for (int r = r0; r < r1; r++) {
 #pragma omp simd aligned(input, output: 32)
         for (int c = 1; c < N - 1; c++) { ... }
     }
 }
```

Os pragmas e a cópia local dos coeficientes são os da AP2 (ver relatório da AP2, seção 5).

### 5.2 Decomposição e primitivas MPI

- **Decomposição 1D por linhas.** Cada processo recebe uma faixa de linhas contíguas da imagem.
- **Ghost zone (halo).** Cada processo guarda L linhas próprias + 1 linha de halo em cima e 1 embaixo.
  As linhas são contíguas na memória, então não é preciso tipo derivado.
- **Bordas da imagem.** A borda externa não é calculada (igual à AP1/AP2). O primeiro e o último processo
  não trocam halo do lado de fora (`MPI_PROC_NULL`).

| Primitiva | Uso |
|---|---|
| `MPI_Init_thread(MPI_THREAD_FUNNELED)` | Híbrido: só a thread mestre chama MPI, sempre fora da região `omp parallel for`. O MPICH entrega o nível pedido. O MPI puro usa `MPI_Init`. |
| `MPI_Cart_create` | Topologia cartesiana 1D, não periódica. |
| `MPI_Cart_shift` | Vizinhos de cima e de baixo (`MPI_PROC_NULL` nas bordas da matriz). |
| `MPI_Scatterv` / `MPI_Gatherv` | Distribuem e juntam as linhas. As versões "v" aceitam um número de linhas diferente por processo (divisão ponderada). |
| `MPI_Irecv` ×2 + `MPI_Isend` ×2 + `MPI_Waitall` | Troca de halo com os dois vizinhos, sem ordem fixa entre envio e recepção. |
| `MPI_Barrier` | Só em volta do laço medido. Dentro do laço, o halo sincroniza só vizinhos. |
| `MPI_Allreduce` (MAX) | Calibração: `reps` vem do processo mais lento. |
| `MPI_Reduce` (MAX, MIN, SUM), `MPI_Gather` | Juntam no rank 0 os tempos de comunicação e de cálculo de cada processo. |

**Por que 1D e não 2D.** Em 2D, cada processo trocaria 4 lados (as colunas precisariam de
`MPI_Type_vector`) e as linhas do SIMD ficariam mais curtas. O ganho do 2D é um volume de halo menor
(≈ 4N/√P contra 2N floats), que importa em rede. Aqui o halo tem no máximo 32 KiB por processo e passa
por memória compartilhada. Por falta de tempo, o 2D não foi implementado.

### 5.3 O que cada passo medido faz

- **Modo halo (principal):** troca de halo + convolução da faixa local + troca dos ponteiros entrada/saída
  (blur iterativo). A imagem fica distribuída; só as bordas entre processos são trocadas. Como a saída de
  um passo é a entrada do próximo, a troca de halo é necessária em todo passo.
- **Modo full (`-DCOMM_FULL`):** `MPI_Scatterv` da imagem inteira + halo + convolução + `MPI_Gatherv`.
  Mede o custo de distribuir e recolher uma imagem a cada passo.

Na AP2, a entrada era a mesma em toda chamada; no modo halo ela muda a cada passo. O trabalho por passo é
o mesmo: `mpi_pure` com 1 processo mede 0,233 ms (N = 1024) contra 0,229 ms do `simd_aligned`.

### 5.4 Outras alterações

- `main.c`: recebe N e T, lê `ROW_WEIGHTS`, mede comunicação e cálculo por processo e escreve os campos
  novos no JSON (seção 2.1). Só o rank 0 aloca a imagem inteira e lê o RAPL.
- `dist.c`: divisão das linhas (igual ou por pesos; cada processo recebe pelo menos 1 linha), topologia,
  `Scatterv`/`Gatherv` e troca de halo.
- `pin_rank.sh`: novo. Posicionamento e `perf stat` por processo (seção 4.2).
- `profile_metrics.py`: chama `mpiexec` com a entrada padrão fechada (o `mpiexec` repassa a entrada ao
  rank 0), cria as FIFOs de cada processo, soma os contadores e calcula os pesos da divisão ponderada.

## 6. Corretude

Os testes (`make hybrid-test`) rodam com `mpiexec -n 1, 2, 3, 4`. Eles comparam o resultado distribuído com
uma referência escalar (tolerância `1e-4`, por causa do FMA) em todas as combinações de:

- N = 10, 64 e **65 (ímpar)**. N = 65 testa a cauda do laço SIMD e o resto da divisão de linhas (65 linhas
  não se dividem igualmente entre 2, 3 ou 4 processos). N = 10 com 4 processos deixa 2 ou 3 linhas por
  processo;
- 1 e 3 passos (halo + convolução + troca). Com 3 passos, um erro no halo aparece nas linhas de fronteira;
- divisão igual e ponderada (peso p + 1 para o processo p);
- MPI puro (1 thread) e híbrido (1 e 3 threads por processo).

Cada teste distribui a matriz com `Scatterv`, faz os passos, junta o resultado com `Gatherv` e compara no
rank 0. Outro teste verifica a divisão: cada processo tem pelo menos 1 linha, as faixas são contíguas e a
soma é N. Os 144 testes passam. Os binários compilam sem avisos com `-Wall`.

## 7. Resultados

Valores por passo, mediana de 10 execuções. Tabelas completas em `resume.md`.

### 7.1 Melhor configuração de cada abordagem

| N | Versão | Configuração | Tempo (ms) | Speedup seq. | Speedup AP1 | Potência (W) | Energia (mJ) | MFLOPS/W |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1024 | Sequencial | `baseline_no_o3` | 16,484 | 1× | 0,01× | 28,8 | 478,2 | 37 |
| | SIMD (AP1) | `simd_aligned` | 0,229 | 72× | 1,00× | 32,6 | 7,56 | 2350 |
| | OpenMP (AP2) | T = 4 | 0,074 | 224× | 3,10× | 64,4 | 4,75 | 3741 |
| | MPI puro | 13×1 ponderada | **0,047** | **354×** | **4,91×** | 98,9 | **4,60** | **3864** |
| | MPI + OpenMP | 8×2 ponderada | 0,066 | 249× | 3,45× | 89,2 | 5,90 | 3010 |
| 2048 | Sequencial | `baseline_no_o3` | 64,475 | 1× | 0,02× | 31,2 | 2015,7 | 35 |
| | SIMD (AP1) | `simd_aligned` | 1,429 | 45× | 1,00× | 32,9 | 47,3 | 1503 |
| | OpenMP (AP2) | T = 16 | 0,610 | 106× | 2,34× | 63,2 | 39,1 | 1821 |
| | MPI puro | 13×1 igual | **0,539** | **120×** | **2,65×** | 78,0 | 42,2 | 1688 |
| | MPI + OpenMP | 2×4 ponderada | 0,601 | 107× | 2,38× | 62,7 | **37,7** | **1886** |
| 4096 | Sequencial | `baseline_no_o3` | 259,325 | 1× | 0,03× | 31,3 | 8162,6 | 35 |
| | SIMD (AP1) | `simd_aligned` | 6,724 | 39× | 1,00× | 32,6 | 220,6 | 1292 |
| | OpenMP (AP2) | T = 8 | **3,259** | **80×** | **2,06×** | 55,7 | **181,3** | **1572** |
| | MPI puro | 8×1 igual | 3,318 | 78× | 2,03× | 58,4 | 193,7 | 1471 |
| | MPI + OpenMP | 2×4 igual | 3,295 | 79× | 2,04× | 57,1 | 188,3 | 1513 |

Em negrito, o melhor valor de cada N.

Em N = 1024, o melhor MFLOPS/W é o MPI puro 4×1 ponderada: 0,058 ms, 4,39 mJ, 4047 MFLOPS/W (4 processos,
só P-cores).

### 7.2 Escalabilidade forte (MPI puro, divisão igual)

Cada linha é uma quantidade de processos (P, com T = 1). Para cada N, há três colunas: o tempo por passo,
**S** = speedup AP1 = T(`simd_aligned`) ÷ T e **E** = eficiência paralela = S ÷ P.

| P | N = 1024 (ms) | S | E | N = 2048 (ms) | S | E | N = 4096 (ms) | S | E |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,233 | 0,98 | 0,98 | 1,425 | 1,00 | 1,00 | 6,735 | 1,00 | 1,00 |
| 2 | 0,114 | 2,00 | 1,00 | 0,898 | 1,59 | 0,80 | 4,698 | 1,43 | 0,72 |
| 3 | 0,094 | 2,44 | 0,81 | 0,788 | 1,81 | 0,60 | 4,033 | 1,67 | 0,56 |
| 4 | 0,063 | 3,64 | 0,91 | 0,686 | 2,08 | 0,52 | 3,539 | 1,90 | 0,47 |
| 5 | 0,103 | 2,23 | 0,45 | 0,712 | 2,01 | 0,40 | 3,859 | 1,74 | 0,35 |
| 6 | 0,076 | 3,02 | 0,50 | 0,689 | 2,07 | 0,35 | 3,673 | 1,83 | 0,31 |
| 7 | 0,065 | 3,54 | 0,51 | 0,652 | 2,19 | 0,31 | 3,505 | 1,92 | 0,27 |
| 8 | 0,060 | 3,83 | 0,48 | 0,620 | 2,31 | 0,29 | **3,318** | **2,03** | 0,25 |
| 9 | 0,074 | 3,09 | 0,34 | 0,576 | 2,48 | 0,28 | 3,355 | 2,00 | 0,22 |
| 10 | 0,070 | 3,29 | 0,33 | 0,566 | 2,53 | 0,25 | 3,440 | 1,95 | 0,20 |
| 11 | 0,068 | 3,36 | 0,31 | 0,559 | 2,55 | 0,23 | 3,477 | 1,93 | 0,18 |
| 12 | 0,070 | 3,26 | 0,27 | 0,568 | 2,51 | 0,21 | 3,575 | 1,88 | 0,16 |
| 13 | 0,070 | 3,29 | 0,25 | **0,539** | **2,65** | 0,20 | 3,566 | 1,89 | 0,15 |
| 14 | 0,061 | 3,74 | 0,27 | 0,552 | 2,59 | 0,18 | 3,567 | 1,89 | 0,13 |
| 15 | **0,059** | **3,88** | 0,26 | 0,560 | 2,55 | 0,17 | 3,561 | 1,89 | 0,13 |
| 16 | 0,060 | 3,82 | 0,24 | 0,562 | 2,54 | 0,16 | 3,599 | 1,87 | 0,12 |

- N = 1024: o MPI puro chega a 3,9× com divisão igual e a 4,9× com divisão ponderada (13 processos,
  seção 7.3). OpenMP e híbrido param em ≈ 3,0–3,5×. Eficiência com 4 processos em P-cores: 0,91 (igual) e
  0,98 (ponderada), contra 0,78 do OpenMP com 4 threads.
- N = 2048: todas as abordagens ficam entre 2,2× e 2,7×.
- N = 4096: todas param em ≈ 2× a partir de 8 núcleos; com 16 núcleos o tempo piora um pouco.

### 7.3 Divisão igual × ponderada (MPI puro)

| N | P | Tempo igual (ms) | Tempo ponderada (ms) | Ganho | Deseq. igual | Deseq. ponderada |
|---|---:|---:|---:|---:|---:|---:|
| 1024 | 5 | 0,103 | 0,071 | 1,44× | 2,30 | 1,57 |
| 1024 | 13 | 0,070 | 0,047 | 1,49× | 2,14 | 1,29 |
| 1024 | 16 | 0,060 | 0,056 | 1,07× | 2,02 | 1,52 |
| 2048 | 6 | 0,689 | 0,650 | 1,06× | 1,58 | 1,03 |
| 2048 | 10 | 0,566 | 0,617 | 0,92× | 1,48 | 1,26 |
| 4096 | 5 | 3,859 | 3,436 | 1,12× | 1,52 | 1,07 |
| 4096 | 13 | 3,566 | 3,497 | 1,02× | 1,51 | 1,12 |

Ganho = tempo igual ÷ tempo ponderada (> 1: a divisão ponderada é mais rápida).

### 7.4 16 núcleos: processos × threads (tempo em ms; melhor divisão)

Em negrito, o menor tempo de cada coluna.

| P × T | N = 1024 | N = 2048 | N = 4096 |
|---|---:|---:|---:|
| OpenMP T = 16 | 0,077 | 0,610 | 3,841 |
| 1×16 | 0,079 | 0,652 | 3,897 |
| 2×8 | 0,069 | 0,650 | 3,728 |
| 4×4 | 0,069 | 0,628 | 3,584 |
| 8×2 | 0,066 | 0,610 | **3,535** |
| 16×1 | **0,056** | **0,549** | 3,580 |

### 7.5 Custo da comunicação: modo halo × modo full (16 núcleos)

| N | P × T | Tempo halo (ms) | Tempo full (ms) | Tempo full ÷ halo | Energia halo (mJ) | Energia full (mJ) | Energia full ÷ halo | Comunicação no full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 16×1 | 0,060 | 0,766 | 12,8× | 5,9 | 71,5 | 12,1× | 97 % |
| 1024 | 1×16 | 0,079 | 0,854 | 10,8× | 5,7 | 27,0 | 4,8× | 74 % |
| 2048 | 16×1 | 0,562 | 4,640 | 8,3× | 47,6 | 416,5 | 8,8× | 96 % |
| 2048 | 1×16 | 0,652 | 2,599 | 4,0× | 42,8 | 96,7 | 2,3× | 67 % |
| 4096 | 16×1 | 3,599 | 17,954 | 5,0× | 278,9 | 1747,0 | 6,3× | 95 % |
| 4096 | 1×16 | 3,897 | 10,844 | 2,8× | 229,8 | 429,4 | 1,9× | 66 % |

### 7.6 Escalabilidade fraca (MPI puro, divisão igual, 1024² pixels por processo)

| N | Processos | Tempo (ms) | Ideal (ms) | Eficiência fraca |
|---|---:|---:|---:|---:|
| 1024 | 1 | 0,233 | 0,233 | 1,00 |
| 2048 | 4 | 0,686 | 0,233 | 0,34 |
| 4096 | 16 | 3,599 | 0,233 | 0,065 |

### 7.7 Misses de cache por processo (MPI puro, 16×1, divisão igual)

| N | Misses L3 por processo (P-core) | Misses L3 por processo (E-core) | Cálculo P-core (ms) | Cálculo E-core (ms) |
|---|---:|---:|---:|---:|
| 1024 | 25 | 26 | 0,025 | 0,046 |
| 2048 | 12,9 mil | 13,4 mil | 0,376 | 0,400 |
| 4096 | 86 mil | 135 mil | 2,337 | 2,893 |

Os misses de L3 por processo caem ≈ 1/P; a soma fica quase constante (N = 4096: 1,72 M com 1 processo,
1,77 M com 16).

### 7.8 Gráficos

Melhor configuração de cada abordagem (o rótulo de cada barra é a configuração):

![Resumo das abordagens](figures/resumo_abordagens.png)
![Tempo por abordagem](figures/tempo_abordagens.png)
![Energia por abordagem](figures/energia_abordagens.png)

Escalabilidade forte (uma linha por abordagem, um painel por N):

![Tempo](figures/forte_tempo.png)
![Speedup](figures/forte_speedup.png)
![Eficiência paralela](figures/forte_eficiencia.png)
![Potência](figures/potencia.png)
![MFLOPS/W](figures/eficiencia_energetica.png)

Divisão igual × ponderada e escalabilidade fraca:

![Tempo por divisão](figures/divisao_ponderada_tempo.png)
![Desequilíbrio por divisão](figures/divisao_ponderada_desequilibrio.png)
![Escalabilidade fraca](figures/escalabilidade_fraca.png)

Misses de cache (soma dos processos e por processo):

![Misses L1](figures/cache_l1.png)
![Misses L2](figures/cache_l2.png)
![Misses L3](figures/cache_l3.png)
![Misses L3 por processo](figures/misses_l3_por_processo.png)

## 8. Análise comparativa

### 8.1 Sequencial × OpenMP × MPI × MPI + OpenMP

- O sequencial é 39–72× mais lento que o SIMD da AP1 e gasta 37–63× mais energia: a maior parte do ganho
  vem da vetorização.
- Sobre o SIMD, o paralelismo dá mais 2–5×.
- Com N = 1024, o **MPI puro é o mais rápido**: 1,58× sobre o melhor OpenMP.
- Com N = 2048, o MPI ainda ganha por pouco (1,13×).
- Com N = 4096, as três abordagens empatam em ≈ 3,3 ms. O OpenMP com 8 threads é o mais rápido e o mais
  econômico.

### 8.2 Por que o MPI puro ganha com N pequeno

1. **Sincronização local.** No modo halo, cada processo espera só os 2 vizinhos. O OpenMP espera as T
   threads no fim de cada `parallel for` (fork/join); com passos de ≈ 0,05 ms esse custo pesa.
2. **Divisão por velocidade.** O OpenMP `static` dá a mesma quantidade de linhas a P-cores e E-cores.
   A divisão ponderada corrige isso no MPI (desequilíbrio 2,1 → 1,3 com 13 processos).
3. **Dados privados.** Cada processo trabalha sempre na sua faixa, que fica no cache do seu núcleo entre os
   passos (N = 1024: ≈ 25 misses de L3 por processo e por passo).

O híbrido fica entre os dois: tem menos processos (menos troca de halo), mas paga o fork/join do OpenMP
dentro de cada processo. Com 16 núcleos, mais processos e menos threads foi mais rápido: 16×1 é o melhor
em N = 1024 e 2048; em N = 4096, 8×2 e 16×1 empatam (3,54 e 3,58 ms). 1×16 ≈ OpenMP em todos os tamanhos.

### 8.3 Memória: o limite com N grande

Com N ≥ 2048 a imagem não cabe na L3 e todos os núcleos disputam a mesma banda de DRAM. A partir de ≈ 8
núcleos o tempo para de cair (N = 4096) e a potência continua subindo (MPI 16×1: 78 W contra 58 W com 8
processos). O resultado é mais energia para o mesmo tempo: 279 mJ com 16 processos contra 194 mJ com 8.

A escalabilidade fraca mostra o mesmo efeito: com 1024² pixels por processo, o tempo deveria ficar em
0,233 ms, mas sobe para 0,69 ms (4 processos) e 3,60 ms (16 processos), porque as imagens de 2048² e
4096² pixels saem da L3 e a banda de memória é compartilhada.

### 8.4 Topologia da CPU e desequilíbrio

- **P = 5 a 7:** o 5º processo cai no segundo thread HT do núcleo do processo 0. Os dois dividem um núcleo
  físico e ficam mais lentos. Com divisão igual, o desequilíbrio salta para 1,5–2,3 e o tempo piora
  (N = 1024: 0,063 ms com 4 processos → 0,103 ms com 5).
- **P = 8:** todos os 4 P-cores têm 2 processos; o caso é simétrico e o desequilíbrio volta a ≈ 1,05.
- **P ≥ 9:** entram os E-cores, ≈ 1,8× mais lentos que um P-core com N = 1024.
- **Quando a divisão ponderada não ajuda:** com N = 2048 e P ≥ 9 ela reduz o desequilíbrio, mas aumenta o
  tempo em até 8 %. Com a memória como limite, P-cores e E-cores calculam quase na mesma velocidade
  (0,376 contra 0,400 ms), e os pesos medidos refletem mais ruído que diferença real. A causa exata do
  aumento de tempo não foi confirmada.

### 8.5 Comunicação e energia

- Distribuir a imagem a cada passo (modo full) custa 2,8–12,8× o tempo e 1,9–12,1× a energia do modo halo;
  66–97 % do tempo vai para `Scatterv`/`Gatherv`.
- O custo cresce com o número de processos: com 16×1, o rank 0 envia 16 mensagens e todos os 16 núcleos
  ficam ativos esperando. Por isso a energia sobe mais que o tempo.
- Com 1×16, a "comunicação" é só uma cópia de memória no próprio processo.
- Conclusão: em memória distribuída, os dados devem ficar distribuídos entre os passos e só as bordas
  devem trafegar.

## 9. Limitações

- **Um nó só.** Não há rede: as mensagens MPI passam por memória compartilhada. Em um cluster, a
  comunicação custaria mais e a divisão 2D poderia compensar.
- **RAPL mede o pacote inteiro** (núcleos, L3, controlador de memória), sem a DRAM. Não é possível separar
  a energia de cada processo.
- **Modo halo × AP2.** A entrada muda a cada passo no modo halo; o custo por passo é o mesmo (controle com
  1 processo), mas não é exatamente o mesmo laço da AP2.
- **Variação com N = 1024.** O tempo do MPI puro com N = 1024 varia mais que na AP2 (seção 4.6).
  Diferenças menores que ≈ 5 % são empate.
- **OpenMP só com T = 1, 2, 4, 8, 16** nesta sessão; a curva completa está na AP2.
- **Misses dos E-cores** podem incluir prefetch (observação da AP2).

## 10. Conclusões

1. **MPI puro foi a abordagem mais rápida com N pequeno:** 0,047 ms em N = 1024 (354× o sequencial, 4,9× o
   SIMD, 1,58× o melhor OpenMP). Sincronização só entre vizinhos e divisão por velocidade explicam o ganho.
2. **Com N grande, a memória é o limite:** em N = 4096 OpenMP, MPI e híbrido empatam em ≈ 2× o SIMD. Mais
   processos só aumentam a potência; o OpenMP com 8 threads é o mais econômico (181 mJ, 1572 MFLOPS/W).
3. **O híbrido não foi o melhor em tempo em nenhum tamanho**, mas foi o mais econômico em N = 2048
   por pouco (2×4: 37,7 mJ contra 38,1 mJ do OpenMP com 8 threads). Com 16 núcleos, mais processos e menos
   threads foi melhor.
4. **A CPU híbrida exige divisão por velocidade.** Com divisão igual, um processo em HT ou em E-core atrasa
   todos. A divisão ponderada deu até 1,49× (N = 1024), mas não ajuda quando a memória é o limite.
5. **A comunicação define a energia.** Mover a imagem inteira a cada passo custa até 12,8× o tempo e 12,1× a
   energia; trocar só o halo custa 4–14 % do tempo quando a carga está equilibrada (P = 4 ou 8).

## 11. Como reproduzir

```bash
git clone https://github.com/lucaomsilva/conv2D.git && cd conv2D
make install/tools                 # inclui mpich e mpich-devel (sudo)
make hybrid-build parallel-build vectorize-build-aligned baseline-build
make hybrid-test                   # corretude: mpiexec -n 1..4
make hybrid-run                    # 174 configurações × 10 execuções (≈ 2 h; precisa de sudo)
make install/analysis-tools        # .venv com matplotlib (uma vez)
make analysis/ap3                  # docs/report/ap3/resume.md e figures/
```

Variáveis para uma execução menor: `EXPERIMENTS`, `SIZES`, `RANKS`, `HYBRID`, `FULL`, `OMP_THREADS`,
`WEIGHTED`, `RUNS`. Exemplo:

```bash
EXPERIMENTS="mpi hybrid" SIZES=1024 RANKS="1 16" HYBRID="4x4" RUNS=2 make hybrid-run
```
