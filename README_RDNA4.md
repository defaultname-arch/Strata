# Strata — RDNA 4 (`gfx1201`) `strata-glimmer` Optimization Fork

> **Unofficial personal fork** of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License), focused specifically on optimizing the `strata-glimmer` HIP inference engine for **AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4)** on Windows.
>
> **비공식 개인 포크**입니다. AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4) Windows 환경에서 **Meta Muse-Glimmer 1.5 30B (`IQ3_S`) + DFlash-2** 추론 속도를 개선하기 위해 `strata-glimmer` HIP 커널만 집중 개조했습니다.

---

## 1. 만든 이유 (Motivation)

Windows + **AMD Radeon RX 9070 XT 16GB (`gfx1201`, 640 GB/s GDDR6) + 32GB RAM** 환경에서 Strata 순정(`0.1.93`)으로 **Meta Muse-Glimmer 1.5 30B (`GSQ-RCO-CHiPS-Abliterated-IQ3_S.gguf`) + DFlash-2 (`Q4_K`)**를 128k 컨텍스트로 구동했을 때, VRAM 오프로딩이 전혀 없는데도(`cpu_ffn=0/0`, 총 VRAM ~14.7 GB) 동급 NVIDIA 카드 대비 속도가 약 2배 느리게 나왔습니다 (`~36.6 tok/s` 디코드, `~568 tok/s` 프리필).

`--profile-ops` 프로파일링과 `gfx1201` AMDGCN 어셈블리(ISA) 분석 결과, 하드웨어 성능 한계가 아니라 아래 **4가지 커널 병목** 때문이었습니다.

1. **RDNA 4 FP8 WMMA 프리필 미구현 (`fp8_pf=0`)**: 프리필이 BF16 64x64 WMMA(~31 TFLOPS)로 실행되어 RDNA 4의 2배 처리량 네이티브 FP8 E4M3 WMMA를 전혀 쓰지 못하고 있었습니다.
2. **`T=16` DFlash-2 검증 어텐션의 스칼라 FP32 폴백**: `run_solo_attention`이 `T > 16`일 때만 WMMA FlashAttention을 사용하여, DFlash-2의 16토큰 검증 패스(`T=16`)가 느린 스칼라 어텐션으로 빠졌고 **전체 디코드 시간의 31.3% (`17.38 ms/round`)**를 잡아먹고 있었습니다.
3. **`IQ3_XXS` / `IQ3_S` / `Q3_K` 양자화 커널의 ISA·LDS 병목**:
   - `iq_sign_negate`의 `t * 0xFFu`가 RDNA 4에서 1/4 속도(4사이클) `v_mul_lo_u32`로 컴파일됨.
   - 2바이트 정렬 블록(`BBYTES % 4 == 2`: `IQ3_XXS`, `IQ3_S`, `Q3_K`, `IQ2_*`)의 `global_load_u16` 분기가 `s_wait_loadcnt 0x0`을 삽입해 소프트웨어 파이프라인을 직렬화함.
   - `IQ3_XXS`의 비정렬 `ds_load_b32 offset:66` 리플레이 및 `s_dx` FP32 LDS 초과(`16.8 KiB` → CU당 3 WG 제한).
4. **Windows WDDM 리팩 여유치 과다 예약 (`2048 MiB`)**: 16GB 카드에서 여유 VRAM이 충분한데도 `iq_repack: repacked=0/222 mats`로 무손실 zero-LUT 리팩이 전혀 동작하지 않았습니다.

---

## 2. 핵심 개조 내역 (5개 HIP 파일)

| 파일 | 주요 변경 사항 |
|---|---|
| `engine/src/glimmer/hip/glimmer_hip_wmma.cuh` | - RDNA 4 네이티브 FP8 E4M3 더블버퍼 `64x128` WMMA GEMM (`k_hip_wmma_dense_fp8_64x128`) 추가<br>- `BBYTES % 4 == 2` 비분기 32-bit 안전 로드 및 소프트웨어 파이프라인(`prefetch` / `eval` / `commit` 분리) 복구<br>- `IQ3_XXS` 4바이트 정렬 `lds_u32_a4` + `__builtin_amdgcn_alignbyte` 적용<br>- `s_dx` / `s_xs32`를 `__half` 128-bit LDS 로드로 전환 (`IQ3_S`/`Q3_K` LDS `16,384 B` → CU당 3→4 WG, `Q4_K` `387.5 → 411.7 GB/s`)<br>- 소형/중형 행렬 Split-K 튜닝(`N ≤ 4096` / `N ≤ 6656`, `GLIMMER_SK_4096` / `GLIMMER_SK_6656`) + `float4` 벡터화 리덕션(`k_hip_splitk_reduce_vec4`)<br>- `Q8_0`(`wkv`) 더블 버퍼 파이프라이닝, `IQ2_S` 4바이트 정렬 로드 최적화, FFN `SiLU→Q8_1` 퓨전(`dispatch_int8_silu_q8_1`) |
| `engine/src/glimmer/hip/glimmer_hip_compat.hpp` | - `iq_sign_negate`의 4사이클 `v_mul_lo_u32`를 1사이클 `v_perm_b32` (`__builtin_amdgcn_perm`)로 교체 |
| `engine/src/glimmer/hip/glimmer_hip_quant.cu` | - `gfx12`용 `hip_f32_to_fp8_e4m3fn`에 2명령 하드웨어 `v_cvt_pk_fp8_f32` (`__builtin_amdgcn_cvt_pk_fp8_f32`) 적용 |
| `engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh` | - DFlash-2 검증(`T=1..16`, GQA 16:1)용 Wave32 FP16 WMMA Split-KV FlashAttention-2 (`k_hip_flash_split_gqa16_wmma`) 추가<br>- DFlash-2 Draft(`M=16`, GQA 4:1)용 `k_hip_flash_split_gqa4_wmma` 추가 (`avg_draft 6.21 → 5.32~5.48 ms`)<br>- 128-bit `uint4` FP16 SWA / 하프블록 단위 Q4_1 벡터화 KV 로더 및 `exp2f` 고속 softmax 적용 |
| `engine/src/glimmer/hip/glimmer_hip_engine.cu` | - RDNA 4에서 FP8 프리필 자동 활성화 (`fp8_pf=1`, `--prefill-fp8 0` 또는 `GLIMMER_BF16_PREFILL=1`로 비활성화 가능)<br>- RDNA 4 솔로 모드(`<=128k ctx`, 가용 VRAM `>=12 GiB`) 자동 `prefill-chunk=512` 적용 (`+33~35%` 프리필 가속)<br>- `run_solo_attention`에서 `T <= 16` Split-KV 경로 및 DFlash-2 Draft 어텐션을 새 WMMA FlashAttention으로 연결<br>- Target/Draft FFN `Up-Proj + SiLU + Q8_1` 퓨전 연결 (`GLIMMER_FUSED_FFN_Q8`)<br>- Windows 솔로 모드 `iq_repack` WDDM 예약치를 `2048 MiB → 512 MiB`로 완화 (`GLIMMER_REPACK_RESERVE_MIB`로 조절 가능) |

---

## 3. 실측 벤치마크 (Benchmarks)

**테스트 환경**
- **GPU**: AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4, Windows 11 WDDM)
- **RAM**: 32GB
- **모델**: `Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_S.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`--ctx 131072 --kv auto`, 오프로딩 없음)

### A. Strata 데스크톱 앱 실사용 체감 (128k 컨텍스트)
| 항목 | 순정 (`0.1.93`) | Phase 3 (`gfx1201`) | Phase 4 (`chunk=512` + Split-K/Draft FA) |
|---|---:|---:|---:|
| **프리필 속도** | `568 tok/s` | `1,182 tok/s` (**2.08x**) | **CLI `1,650~1,669 tok/s` (~2.9x)** |
| **디코드 응답 속도** | `36.6 tok/s` | `54.0 tok/s` (**1.48x**) | **라운드당 `-8~9%` (`Target 30.4~30.7 ms`, `Draft 5.3~5.5 ms`)** |

### B. CLI 통제 A/B 벤치마크 — 16,384 토큰 롱 컨텍스트 (128k ctx)
| 항목 | 순정 (`0.1.93`) | Phase 3 (`gfx1201`) | **Phase 4 (`gfx1201`)** | 누적 개선 폭 |
|---|---:|---:|---:|---:|
| **프리필 (16,384 tok)** | `28.50s` (`575 tok/s`) | `13.99s` (`1,171 tok/s`) | **`10.53s` (`1,556~1,569 tok/s`)** | **2.71~2.73x** |
| **30B Target 1라운드 (`avg_target`)** | `58.27 ms` | `32.55 ms` | **`32.24 ms`** (2k: `30.39~30.70 ms`) | **1.81x (-26.03 ms)** |
| **디코드 속도 (`tok/s`, `--temp 0.0`)** | `47.21 tok/s` (`--suffix 0`) | `72.03 tok/s` (`--suffix 0`) | **`85.72 tok/s`** (`suffix=1`) | — |
| **전체 소요 시간 (`wall_s`)** | `31.19s` | `15.76s` | **`11.27s`** | **2.77x** |
| **VRAM 점유** | `12.30 GiB` | `12.59 GiB` | `12.62 GiB` | `+0.32 GiB` |

### C. CLI 통제 A/B 벤치마크 — 2,048 토큰 (`--temp 0.0`) & 커널 프로파일 (`--profile-ops`)
| 항목 | 순정 (`0.1.93`) | Phase 3 (`gfx1201`) | **Phase 4 (`gfx1201`)** | 누적 개선 폭 |
|---|---:|---:|---:|---:|
| **프리필 (2,048 tok)** | `3.48s` (`588 tok/s`) | `1.65s` (`1,240 tok/s`) | **`1.24s` (`1,650~1,669 tok/s`)** | **2.81~2.84x** |
| **30B Target 1라운드 (`avg_target`)** | `46.69 ms` | `32.23 ~ 32.93 ms` | **`30.39 ~ 30.70 ms`** | **1.52 ~ 1.54x** |
| **DFlash-2 Draft (`avg_draft`, 순수)** | `7.0+ ms` | `6.21 ms` | **`5.32 ~ 5.48 ms`** | **-0.7~0.9 ms vs Phase 3** |
| **`cat=attn` (52레이어 어텐션)** | `17.377 ms/r` | `2.879 ms/r` | `2.879 ms/r` | **6.04x** |
| **`qt=18` (`IQ3_XXS`, 76행렬)** | `10.479 ms/r` (`225 GB/s`) | `6.791 ms/r` (`355 GB/s`) | `6.791 ms/r` (`355 GB/s`) | **1.54x** (단독 커널 `506~519 GB/s`) |
| **`cat=ffn_gu` / `ffn_dn`** | `18.449 / 9.255 ms/r` | `13.919 / 7.724 ms/r` | `SiLU→Q8_1` 퓨전 적용 | `402 / 374 GB/s` + 56런치 제거 |
| **계측 합계 (`total_accounted`)** | `55.433 ms/r` | `34.709 ms/r` | `34.709 ms/r` 미만 | **1.60x+ (-20.72 ms/r+)** |
| **Greedy 정합성 (`BF16`)** | 기준 | 64/64 비트 일치 | **`chunk=256` vs `512` 32/32 비트 일치** | 출력 훼손 없음 |

---

## 4. 빌드 및 Strata 연동 방법 (Windows, `gfx1201`)

### 요구 사항
- Windows 10/11 + Visual Studio 2022 C++ Build Tools (MSVC + Windows 10/11 SDK + Ninja)
- ROCm HIP SDK for Windows (예: Python `_rocm_sdk_devel` 또는 `C:\Program Files\AMD\ROCm\*`)
- CMake

### 빌드
```powershell
powershell -ExecutionPolicy Bypass -File .\build_gfx1201.ps1
# ROCm 경로를 직접 지정하려면:
powershell -ExecutionPolicy Bypass -File .\build_gfx1201.ps1 -RocmPath "C:\path\to\rocm" -Arch gfx1201
```
빌드 결과물은 `build-gfx1201\strata-glimmer.exe` (~10.3 MB)에 생성됩니다.

### Strata 데스크톱 앱에 안전하게 연결하기
Strata의 순정 엔진 폴더(`%LOCALAPPDATA%\Strata\components\shapes\glimmer\engine\...\engine-component.json`)에는 SHA-256 해시와 Ed25519 서명이 들어 있으므로 **순정 파일을 덮어쓰지 말고**, 아래처럼 모델 실행 JSON만 연결하세요.

1. Strata 순정 엔진 폴더에서 런타임 DLL 6개(`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`, `MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`)를 `build-gfx1201\` 폴더로 복사합니다.
2. `%LOCALAPPDATA%\Strata\install\strata-glimmer-*.json`을 백업한 뒤 `"exe"`를 빌드된 `build-gfx1201\strata-glimmer.exe` 절대 경로로 변경합니다.
3. 평소처럼 Strata 앱을 실행하고 로그에 `fp8_pf=1`이 찍히는지 확인합니다.

### 유용한 환경 변수 / 옵션
- `GLIMMER_BF16_PREFILL=1` 또는 `--prefill-fp8 0`: FP8 프리필 대신 기존 BF16 프리필 사용
- `--prefill-chunk 256`: 기본 자동 `512` 대신 `256` 프리필 청크 사용 (VRAM 절약)
- `GLIMMER_REPACK_RESERVE_MIB=1024`: 다른 GPU 앱을 많이 띄울 때 WDDM 리팩 여유 VRAM을 더 보수적으로 확보 (기본 512 MiB)
- `GLIMMER_SK_4096` / `GLIMMER_SK_6656`: 소형/중형 행렬 Split-K 분할 수 조절 (기본 `2`)
- `GLIMMER_FUSED_FFN_Q8=0`: FFN `Up-Proj + SiLU + Q8_1` 퓨전 비활성화
- `GLIMMER_DRAFT_FA_WMMA=0` / `GLIMMER_DF_SPLITS`: DFlash-2 Draft WMMA FlashAttention 비활성화 / Split-KV 수 조절 (기본 `16`)

---

## 5. 한계 및 주의사항 (Limitations & Caveats)

1. **단일 환경 검증**: **Windows 11 + AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4)** 조합에서만 실측 검증되었습니다. Linux(ROCm), RDNA 3 (`gfx11xx`), RDNA 2 (`gfx103x`), 멀티 GPU 환경에서는 테스트되지 않았습니다.
2. **FP8 프리필 정밀도**: `fp8_pf=1`은 E4M3 양자화를 거치므로, 결정론적 Greedy(`--temp 0.0`)에서 상위 후보 확률이 비슷한 경우 BF16 프리필과 첫 토큰 선택이 달라질 수 있습니다(출력 품질 자체는 자연스럽습니다). 완전한 BF16 정합성이 필요하면 `--prefill-fp8 0` 또는 `GLIMMER_BF16_PREFILL=1`을 사용하세요.
3. **WDDM VRAM 여유 공간**: 솔로 모드 `iq_repack` 예약치를 `2048 MiB → 512 MiB`로 낮췄기 때문에, Strata와 함께 게임·영상 편집·다수 브라우저 탭 등 VRAM을 많이 쓰는 앱을 동시에 실행하면 WDDM 시스템 RAM 스필이 발생할 수 있습니다. 이 경우 `GLIMMER_REPACK_RESERVE_MIB`를 높여 사용하세요.
4. **적용 범위 제한**: `strata-glimmer`(Meta Muse-Glimmer 1.5 30B HIP 엔진)만 최적화되어 있습니다. Strata의 다른 모델 엔진이나 CPU 비전 인코더(`mmproj --vision-mode cpu`)는 변경하지 않았습니다.
5. **DFlash-2 호스트 셀렉터 병목 잔존**: 16GB VRAM 제약상 DFlash-2 셀렉터(`256x202048` BF16 × 2)는 CPU(`host_sel=1`)에서 실행되어 라운드당 `avg_draft ≈ 6ms`가 고정적으로 소요됩니다. 또한 `cat=qkvg` 등 소형 행렬과 `avg_target` 추가 단축 여지는 아직 남아 있습니다.
6. **Strata 앱 설정 초기화 가능성**: Strata 메이저 업데이트(`state_epoch` 리프레시)나 UI에서 모델을 재준비(Prepare)하면 설정 JSON의 `"exe"`가 순정(`component:strata-glimmer`)으로 되돌아갈 수 있습니다(개조 바이너리 파일 자체는 덮어씌워지지 않으므로 JSON의 `"exe"`만 다시 지정하면 됩니다).

---

## License

Upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata)와 동일한 **MIT License**를 따릅니다 ([`LICENSE`](LICENSE)).
