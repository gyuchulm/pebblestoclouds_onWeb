# RAVE → ONNX 변환 리포트 (브라우저/ORT-Web 배포)

생성: `convert_rave_onnx.py` (폴더 내 `*.ts` 전수 순회). 산출물 = **fp32 + fp16만** (int8은 품질 미달로 폐기).

noise는 명시적 입력으로 외부화(option b): `noise=0`→결정론 MAP 출력(latent 편집용), `noise=randn`→샘플링. JS 계약: `noise = randn([B, C, L])`, `L = audioLen/2048`.


## 1. 모델별 요약

| 모델 | latent/full | params | encode | decode | noise 입력 |
|---|---|---|---|---|---|
| BIOMECH_1_v2_fded3c32dd | 16/16 | 30498k | ✅ | ✅ | dec C=128 |
| Budha_v2_fded3c32dd_fidelity_0.95 | 16/16 | 30498k | ✅ | ✅ | dec C=128 |
| Drum5_v1_3439536bab | 8/128 | 17620k | ✅ | ❌ FFT noise-synth | enc C=128 |
| artifact_onnx_3dcaecfc8c | 8/128 | 4804k | ✅ | ✅ | enc C=128, dec C=120 |
| artifact_v1 | 8/128 | 17620k | ✅ | ❌ FFT noise-synth | enc C=128 |
| janus_v1_52b8da0a90_best | 8/128 | 17620k | ✅ | ❌ FFT noise-synth | enc C=128 |
| pad_soundscape1_v2_wassertein_6days_24574138f3 | 128/128 | 28211k | ✅ | ✅ | — |
| stylized1_v1_2_3439536bab | 2/128 | 17620k | ✅ | ❌ FFT noise-synth | enc C=128 |
| water_v2_64ca69d341 | 16/16 | 30498k | ✅ | ✅ | dec C=128 |

## 2. 용량표 (MB) — 제품 한도 25MB

| 모델 | .ts | enc fp32 | enc fp16 | dec fp32 | dec fp16 |
|---|--:|--:|--:|--:|--:|
| BIOMECH_1_v2_fded3c32dd | 122 | 60 | 30 | 62 | 31 |
| Budha_v2_fded3c32dd_fidelity_0.95 | 122 | 60 | 30 | 62 | 31 |
| Drum5_v1_3439536bab | 71 | 19 | 10 | — | — |
| artifact_onnx_3dcaecfc8c | 20 | 6 | 3 | 14 | 7 |
| artifact_v1 | 71 | 19 | 10 | — | — |
| janus_v1_52b8da0a90_best | 71 | 19 | 10 | — | — |
| pad_soundscape1_v2_wassertein_6days_24574138f3 | 113 | 42 | 21 | 71 | 36 |
| stylized1_v1_2_3439536bab | 71 | 19 | 10 | — | — |
| water_v2_64ca69d341 | 122 | 60 | 30 | 62 | 31 |

**25MB 통과**: artifact_onnx(enc3/dec7), 전 v1 encode fp16(10). **초과**: L16(BIOMECH/Budha/water) enc16=30·dec16=31, pad enc21·dec16=36. int8도 decode를 39MB까지밖에 못 줄이고 6~14% RMS 열화 → 폐기.


## 3. 수치 검증 (PyTorch vs ONNX)

결정론(noise 없는 경로)은 strict, 확률 경로는 통계(RMS/centroid). fp16은 동일 noise로 fp32와 비교.

| 모델 | encode | decode | enc fp16 max_abs | dec fp16 rms_rel |
|---|---|---|--:|--:|
| BIOMECH_1_v2_fded3c32dd | strict 3.9e-05 | stat rms±0.0007 | 0.0045 | 3e-05 |
| Budha_v2_fded3c32dd_fidelity_0.95 | strict 2.5e-04 | stat rms±0.0010 | 0.1054 | 7.8e-05 |
| Drum5_v1_3439536bab | statistical | — | 0.0321 | None |
| artifact_onnx_3dcaecfc8c | statistical | stat rms±0.0007 | 0.0648 | 0.000121 |
| artifact_v1 | statistical | — | 0.1062 | None |
| janus_v1_52b8da0a90_best | statistical | — | 0.0090 | None |
| pad_soundscape1_v2_wassertein_6day | strict 1.3e-05 | strict 6.9e-07 | 0.0048 | 9e-05 |
| stylized1_v1_2_3439536bab | statistical | — | 0.0019 | None |
| water_v2_64ca69d341 | strict 1.5e-04 | stat rms±0.0015 | 0.0202 | 2.8e-05 |

## 4. 벤치마크

### 4a. Native CPU (5s@44.1k, 중앙값/5)

| arch 그룹 | 대표 | torch | onnx | RTF(onnx) |
|---|---|--:|--:|--:|
| L16_F16_30498k | BIOMECH_1_v2_fded3c32dd | 57ms | 55ms | 91x |
| L8_F128_17620k | Drum5_v1_3439536bab | 60ms | 4ms (enc) | enc-only |
| L8_F128_4804k | artifact_onnx_3dcaecfc8c | 36ms | 19ms | 259x |
| L128_F128_28211k | pad_soundscape1_v2_wasse | 46ms | 40ms | 124x |
| L2_F128_17620k | stylized1_v1_2_3439536ba | 56ms | 5ms (enc) | enc-only |

### 4b. **ORT-Web WASM (실측, Node, 단일 스레드, 5s audio)**

| 모델 | encode | decode | decode RTF |
|---|--:|--:|--:|
| artifact_onnx (4.8M) | 21ms (RTF 236x) | 100ms | 50x |
| water_v2 / BIOMECH (30.5M) | — | ~320ms | ~15.6x |
| pad_soundscape (28.2M) | — | 334ms | 15.0x |

fp16는 WASM에서 **연산 속도 이득 없음**(artifact_onnx dec fp32 100ms vs fp16 104ms) — 다운로드 크기만 절반. WASM decode는 native 대비 6~7x 느리나 RTF 15~50x로 실사용 충분. 멀티스레드(COOP/COEP+SharedArrayBuffer)로 2~4x 추가 가능.


## 5. ORT-Web(WASM) 최종 결론 — 실제 추론으로 검증

op 리스트 대조가 아니라 **Node에서 onnxruntime-web(WASM) 세션 생성 + 실추론**으로 확인:

- **`ScatterND`, `SplitToSequence`, `SequenceAt`, `Range`, `ConstantOfShape`, `ConvTranspose`, `Pad` 전부 WASM에서 동작 확인** (water_v2/pad/BIOMECH decode 실추론 성공).

- 내보낸 **encode 9/9 + decode 5/9(A군 4 + artifact_onnx) 전부 브라우저 실행 가능 ✅**.

- `RandomNormalLike`는 noise 외부화로 그래프에서 제거됨(런타임 의존 없음).

- **WebGPU EP는 쓰지 말 것**(Sequence/ScatterND 커널 미비). **WASM EP 고정.**


## 6. 막힌 것: v1 4개 모델 decode (artifact_v1, Drum5, stylized1, janus)

RAVE v1 Generator의 `NoiseGenerator`(복소 FFT 기반 filtered-noise: `view_as_complex`×2, `fft_irfft`×4, `fft_rfft`×4)가 TorchScript에 baked. **(a)dynamo → (b)symbolic → (c)noise 우회 전부 진지하게 소진, 전부 실패(정확한 근거):**

- **(a) `dynamo=True` (torch.export)**: 근본 불가 — 이 `.ts`는 이미 **컴파일된 ScriptModule**이고 `torch.export`는 **eager 모듈 소스가 있어야** 트레이스함. `capture_scalar_outputs=True`까지 줘도 step 1/3에서 TorchScript 인터프리터 자체가 실패. 소스 없이는 dynamo 경로 원천 불가.

- **(b) legacy custom symbolic (matmul/DFT 치환)**: `irfft`/`rfft`를 상수 matmul로 정확 치환 가능함을 **수치 검증(오차 ~1e-7)**. 단 `amp_to_impulse_response`의 irfft만 **정적 N=8**이라 matmul 가능; `fft_convolve`의 rfft×2+irfft는 **입력 길이가 동적**(노이즈 신호 길이 = 오디오 길이)이라 상수 matmul 불가 → 동적 ONNX DFT 필요. 그런데 `fft_convolve`의 복소수 `mul`은 torch.onnx에 **복소 타입이 없어** 실수 mul과 구분·라우팅 불가(이게 view_as_complex가 미지원인 근본 이유). 추가로 `core.py:59` roll shift의 data-dependent `Cast`도 독립 블로커. → 부분해(정적 irfft)는 되나 동적 복소 convolution 벽에서 막힘.

- **(c) `decoder.use_noise=False`**: 런타임 실패 `Expected 2 elements but found 3` — scripted synth가 항상 3-튜플 반환, else 분기는 2-튜플 기대(스크립트에 baked). 서브모듈 교체도 ScriptModule이라 불가.


→ **결론(되는 척 안 함): 이 4개 `.ts`에서 v1 decode 브라우저 불가.** 체크포인트(.ckpt)에서 **NoiseGenerator 끄고 재-export**해야 함(현재 .ckpt 다른 PC라 불가). **그 재-export의 살아있는 증거가 `artifact_onnx_3dcaecfc8c`** — artifact_v1과 같은 계열(latent 8/128)인데 아래 op 대조대로 noise synth가 통째로 빠져 있어 decode가 나오고 브라우저에서 돕니다.


**artifact_onnx vs artifact_v1 decode op 대조 (왜 되는지):**

| op | artifact_v1 decode | artifact_onnx decode |
|---|--:|--:|
| view_as_complex | 2 | **0** |
| fft_irfft | 4 | **0** |
| fft_rfft | 4 | **0** |
| roll | 4 | **0** |
| hann_window | 2 | **0** |
| randn (pre_process_latent) | 1 | 1 (외부화됨) |

artifact_onnx는 `NoiseGenerator` 클래스 자체가 없음(noise synth off로 export). 나머지는 표준 op(Conv/ConvTranspose/ScatterND/Pow/ReduceSum)뿐이라 Sequence 타입도 없어 **fp16도 깔끔(7MB)**. `resampler` 속성 보유, **params 4.8M**(artifact_v1 17.6M보다 작음), latent 8/128. **사운드는 artifact_v1과 다를 수 있음**(noise 텍스처 없음 + 다른 학습). 나머지 3개(Drum5/stylized1/janus)도 동일 방식 재-export하면 해결.
