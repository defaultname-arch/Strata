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

## 2. 핵심 개조 내역 (HIP 엔진 + 빌드 스크립트)

| 파일 | 주요 변경 사항 |
|---|---|
| `engine/src/glimmer/hip/glimmer_hip_wmma.cuh` | - RDNA 4 네이티브 FP8 E4M3 더블버퍼 `64x128` WMMA GEMM (`k_hip_wmma_dense_fp8_64x128`) 추가<br>- `BBYTES % 4 == 2` 비분기 32-bit 안전 로드 및 소프트웨어 파이프라인(`prefetch` / `eval` / `commit` 분리) 복구<br>- `IQ3_XXS` 4바이트 정렬 `lds_u32_a4` + `__builtin_amdgcn_alignbyte`, `IQ3_S`/`Q2_K` 호이스팅<br>- **`MainLdsT` 특수화 + `IQ3`/`IQ2` LDS 상주 LUT** (`IQ3_XXS` 1KB LUT 4 WG/CU 유지, 단독 `-1.58 ms/r`)<br>- `s_dx` / `s_xs32`를 `__half` 128-bit LDS 로드로 전환 (`IQ3_S`/`Q3_K` LDS `16,384 B` → CU당 3→4 WG, `Q4_K` `387.5 → 411.7 GB/s`)<br>- 소형/중형 행렬 Split-K 튜닝(`N ≤ 4096` / `N ≤ 6656`, `GLIMMER_SK_4096` / `GLIMMER_SK_6656`) + `float4` 벡터화 리덕션(`k_hip_splitk_reduce_vec4`)<br>- `Q8_0`(`wkv`) 더블 버퍼 파이프라이닝, `IQ2_S` 4바이트 정렬 로드 최적화, FFN `SiLU→Q8_1` 퓨전(`dispatch_int8_silu_q8_1`) |
| `engine/src/glimmer/hip/glimmer_hip_compat.hpp` | - `iq_sign_negate`의 4사이클 `v_mul_lo_u32`를 1사이클 `v_perm_b32` (`__builtin_amdgcn_perm`)로 교체 |
| `engine/src/glimmer/hip/glimmer_hip_quant.cu` | - `gfx12`용 `hip_f32_to_fp8_e4m3fn` 및 **4-way 패킹 `hip_pack4_fp8_e4m3fn`** (`v_cvt_pk_fp8_f32` 2명령 + `uint32` 스토어)<br>- `Q3_K` 스케일 호이스팅, `IQ2`/`IQ3`/`Q2_K`/`IQ4_XS` FP8 역양자화 벡터화 |
| `engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh` | - DFlash-2 검증(`T=1..16`, GQA 16:1)용 Wave32 FP16 WMMA Split-KV FlashAttention-2 (`k_hip_flash_split_gqa16_wmma`) 추가<br>- DFlash-2 Draft(`M=16`, GQA 4:1)용 `k_hip_flash_split_gqa4_wmma` 추가<br>- 128-bit `uint4` FP16 SWA / 하프블록 단위 Q4_1 벡터화 KV 로더 및 `exp2f` 고속 softmax 적용 |
| `engine/src/glimmer/hip/glimmer_hip_kernels.cuh` | - **네이티브 GPU `Q4_K` DFlash-2 체인 셀렉터** (`k_dflash_selector_chain15_q4k`, `55.5 MiB` vs BF16 `197.3 MiB`)<br>- 선택적 2단계 Split-Vocab Top-64 (`k_extract_top64_s1`, 기본 비활성화) |
| `engine/src/glimmer/glimmer_model.hpp` | - DFlash-2 `Q4_K` 셀렉터 테이블을 CPU BF16 변환 없이 GPU에 직접 로드(`keep_selector_q4k`) |
| `engine/src/glimmer/hip/glimmer_hip_engine.cu` | - RDNA 4 FP8 프리필 자동 활성화 (`fp8_pf=1`) + **가용 VRAM 기반 자동 `chunk=1024/512`**<br>- **Windows 솔로 `iq_repack` WDDM 스필 수정**: 예약치 `512 → 1024 MiB` 복구 및 RDNA 4 `IQ3_XXS`/`IQ3_S` 리팩 제외<br>- GPU `Q4_K` 셀렉터 자동 활성화, Target/Draft FFN 퓨전 및 Draft WMMA FlashAttention 연결 |
| `build_gfx1201.ps1` | - `rocm-sdk path --root` 자동 인식, `HIP_PLATFORM=amd` 설정, ROCm Clang 22 `<cmath>` 호환을 위한 VS 2022(MSVC 14.4x) 우선 탐색 |

---

## 3. 실측 벤치마크 (Benchmarks)

**테스트 환경**
- **GPU**: AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4, Windows 11 WDDM)
- **RAM**: 32GB
- **모델**: `Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_S.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`--ctx 131072 --kv auto`, 오프로딩 없음)

### A. Strata 데스크톱 앱 실사용 체감 (128k 컨텍스트)
| 항목 | 순정 (`0.1.93`) | Phase 3 (`gfx1201`) | Phase 4 | **Phase 5 (현재)** |
|---|---:|---:|---:|---:|
| **프리필 속도** | `568 tok/s` | `1,182 tok/s` (**2.08x**) | `1,534 tok/s` (16k 실사용) | **CLI `1,780~1,861 tok/s` (~3.21x @ 16k)** |
| **디코드 응답 속도** | `36.6 tok/s` | `54.0 tok/s` (**1.48x**) | 채팅 `74.0 tok/s` (구조화 `304.6`) | **`Target 29.9~30.3 ms`, `Draft 4.96~5.15 ms`** |

### B. CLI 통제 A/B 벤치마크 — 16,384 토큰 롱 컨텍스트 (128k ctx)
| 항목 | 순정 (`0.1.93`) | Phase 3 (`gfx1201`) | Phase 4 (`gfx1201`) | **Phase 5 (`gfx1201`)** | 누적 개선 폭 |
|---|---:|---:|---:|---:|---:|
| **프리필 (16,384 tok)** | `28.50s` (`575 tok/s`) | `13.99s` (`1,171 tok/s`) | `10.53s` (`1,556 tok/s`) | **`8.87~8.88s` (`1,845~1,847 tok/s`)** | **3.21x** |
| **30B Target 1라운드 (`avg_target`)** | `58.27 ms` | `32.55 ms` | `32.24 ms` | **`30.09 ms`** (`temp=1.0`: `31.14 ms`) | **1.94x (-28.18 ms)** |
| **디코드 속도 (`tok/s`, `--temp 0.0`)** | `47.21 tok/s` (`--suffix 0`) | `72.03 tok/s` (`--suffix 0`) | `85.72 tok/s` (`suffix=1`) | **`96.57 tok/s`** (`suffix=1`) | — |
| **전체 소요 시간 (`wall_s`)** | `31.19s` | `15.76s` | `11.27s` | **`9.52s`** | **3.28x** |
| **VRAM 점유** | `12.30 GiB` | `12.59 GiB` | `12.62 GiB` (`free=0.21 GiB`, 스필) | **`12.67 GiB` (`free=0.46 GiB`, 스필 0)** | — |

### C. CLI 통제 A/B 벤치마크 — 2,048 토큰 (`--temp 0.0`) & 커널 프로파일 (`--profile-ops`)
| 항목 | 순정 (`0.1.93`) | Phase 3 (`gfx1201`) | Phase 4 (`gfx1201`) | **Phase 5 (`gfx1201`)** | 누적 개선 폭 |
|---|---:|---:|---:|---:|---:|
| **프리필 (2,048 tok)** | `3.48s` (`588 tok/s`) | `1.65s` (`1,240 tok/s`) | `1.24s` (`1,650 tok/s`) | **`1.10~1.15s` (`1,780~1,861 tok/s`)** | **3.03~3.17x** |
| **30B Target 1라운드 (`avg_target`)** | `46.69 ms` | `32.23 ~ 32.93 ms` | `30.39 ~ 30.70 ms` (스필 `33.10 ms`) | **`29.94 ~ 30.28 ms`** | **1.54 ~ 1.56x** |
| **DFlash-2 Draft (`avg_draft`, 순수)** | `7.0+ ms` | `6.21 ms` | `5.32 ~ 5.48 ms` | **`4.96 ~ 5.15 ms`** (`16k: 5.02 ms`) | **-2.0 ms+** |
| **`lm_head` (`IQ4_XS`) 실효 대역폭** | — | — | `574.7 GB/s` | **`586.8 GB/s` (640 GB/s의 91.7%)** | — |
| **계측 합계 (`total_accounted`)** | `55.433 ms/r` | `34.709 ms/r` | `41.593 ms/r` (스필 `48.440 ms/r`) | **`37.371 ms/r`** | **-18.06 ms/r** |
| **Greedy 정합성 (`BF16` & `temp=1.0`)** | 기준 | 64/64 비트 일치 | 32/32 비트 일치 | **`chunk=256` vs `1024` & `LUT=0` vs `31` 64/64 비트 일치** | 출력 훼손 없음 |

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
- `--prefill-chunk 512` / `GLIMMER_AUTO_CHUNK=512`: 자동 `1024/512` 프리필 청크 오버라이드
- `GLIMMER_REPACK_RESERVE_MIB=1024`: Windows WDDM 리팩 여유 VRAM 예약치 (기본 `1024 MiB`, `GLIMMER_REPACK_IQ3=1`로 IQ3 리팩 강제 허용)
- `GLIMMER_LDS_LUT_MASK=31`: `IQ3`/`IQ2` LDS 상주 LUT 비트마스크 (`1`: IQ3_XXS, `2`: IQ3_S, `4`: IQ2_XXS, `8`: IQ2_XS, `16`: IQ2_S)
- `GLIMMER_GPU_Q4K_SEL=0`: 네이티브 GPU `Q4_K` DFlash-2 셀렉터 비활성화 (기존 Host BF16 폴백)
- `GLIMMER_SPLIT_TOP64=1`: 2단계 Split-Vocab Top-64 검증 활성화 (기본 `0`, 1-pass가 더 빠름)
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
