# SpecRQ: VQ-compressed KV draft for self-speculative decoding (공유본)

Llama-3.1-8B-Instruct의 draft KV cache를 2 bit VQ로 압축해 self-speculative decoding을 하는 연구의 공유본입니다. 설명 문서, 설정, framework 코드, 그리고 best 설정을 돌리는 데 필요한 핵심 코드만 담았습니다. 개별 실험 드라이버와 결과 파일은 뺐습니다.

## 한눈에 보기

draft KV cache를 **d4 K256 VQ(원소당 2 bit)**로 압축합니다. codebook은 (layer, K/V, KV head)마다 하나이고, head 안의 모든 위치가 공유합니다. KV 크기는 bf16의 약 1/7.5이고, H200에서 AR 대비 1.20–1.43배 빠릅니다.

## 모델

| 항목 | 값 |
| --- | --- |
| 모델 | Llama-3.1-8B-Instruct (파라미터 8B) |
| layer | 32 |
| hidden 크기 | 4096 |
| attention | GQA: query head 32, KV head 8 (KV head 하나를 query head 4개가 공유) |
| head 차원 | 128 |
| 최대 문맥 | 128k 토큰 |
| target | bf16 가중치 + bf16 KV |
| draft | INT4 가중치 (Marlin, group 128) + VQ KV |

## Codebook 설정

| 항목 | 값 |
| --- | --- |
| 형식 | VQ 1 stage, sub-vector 4차원, entry 256개 |
| code | 4차원마다 8 bit (1 byte) |
| 비트 | 원소당 2 bit (+ block 평균 0.125 bit) |
| codebook 개수 | layer × K/V × KV head마다 1개 = 32 × 2 × 8 = 512개 |
| head 안 위치 | head의 32개 위치가 같은 codebook 공유 |
| head 간 | 공유 안 함 |
| 크기 | 개당 2 KiB (fp16), 전체 1 MiB |
| 양자화 전 처리 | RoPE 적용 후 값에서 128토큰 block 평균을 빼고 채널별 표준편차로 나눔 |
| 원본 유지 | 첫 16토큰(sink)과 최근 128토큰은 bf16 그대로 |

## KV 크기

| KV 형식 | 토큰 하나 (32 layer 합) | 128k 시퀀스 하나 |
| --- | --- | --- |
| bf16 | 128 KiB | 16 GiB |
| VQ (2 bit + block 평균) | 17 KiB | 2.1 GiB |

## 처리 과정: post-RoPE와 block 평균

RoPE를 적용한 뒤의 K는 위치에 따라 회전하므로, 채널별 분포가 문맥 위치를 따라 천천히 바뀝니다. 그래서 128토큰 block마다 채널별 평균을 빼서 위치에 따라 변하는 성분은 평균으로 따로 들고 가고, codebook은 남은 잔차만 표현하게 합니다.

### 1. Codebook 학습 (오프라인, 한 번)

1. **데이터:** 학습용 시퀀스 16개에서 토큰 4096개씩 무작위로 뽑습니다. 시퀀스마다 RoPE 위치 offset을 0–128k 범위에서 무작위로 줘서, 128k 문맥의 회전 각도가 학습에 들어가게 합니다.
2. **block 평균 빼기:** 절대 위치 기준 128토큰 block마다 (layer, K/V, KV head, 채널)별 평균을 구해 뺍니다. 첫 block은 sink 16토큰을 빼고 평균을 냅니다.
3. **채널 표준편차:** 평균을 뺀 값의 (head, 채널)별 표준편차를 구해 codebook과 함께 저장합니다. 추론 때도 이 값을 그대로 씁니다.
4. **k-means:** (x − block 평균) / 표준편차를 4차원 sub-vector 32개로 나누고, head마다 codeword 256개를 k-means로 학습합니다.
5. **e2e fine-tune:** 같은 block 평균 처리를 넣은 채로 모델 전체를 돌리며, target과 draft의 다음 토큰 분포 차이(total variation)를 줄이도록 codeword를 조정합니다 (300 step).

**학습 목표 (objective)**

- **k-means 초기화:** 정규화된 sub-vector와 가장 가까운 codeword 사이 거리 제곱의 합을 줄입니다. z는 (x − block 평균) / 표준편차를 4차원씩 자른 sub-vector, a는 고른 codeword 번호입니다.

```latex
\min_{C} \sum_{t,j} \lVert z_{t,j} - C[a_{t,j}] \rVert^2
```

- **e2e fine-tune (total variation):** target과 draft의 다음 토큰 분포 차이를 줄입니다. draft는 VQ KV(block 평균, sink, 최근 128토큰 bf16 포함)로 계산합니다.

```latex
\mathcal{L} = \mathbb{E}_t \left[ \frac{1}{2} \sum_v \left| p_{\mathrm{target}}(v) - p_{\mathrm{draft}}(v) \right| \right]
```

- 이 값은 sampling 방식 spec dec에서 1 − 수락 확률과 같습니다. 우리는 greedy를 쓰므로, top-1 일치를 부드럽게 근사한 목표입니다.
- 학습하는 값은 codeword와 채널별 표준편차입니다. codeword 선택(argmin)은 straight-through gradient로 넘깁니다.
- 데이터는 8192토큰 시퀀스(pile 24개, instruct 16개)이고, 위치 offset은 0–128k에서 뽑습니다. 따로 떼어 둔 시퀀스에서 TV가 가장 낮은 checkpoint(300 step 중 250번째)를 씁니다.
- 함께 비교한 목표: 재구성 MSE, layer별 attention 출력 오차, KL, top-1 cross-entropy와 이들의 조합.

### 2. 실제 추론 (온라인)

1. **prefill:** 프롬프트의 K, V를 RoPE 적용 후 값으로 계산합니다. target은 이 bf16 KV를 그대로 보관합니다.
2. **draft용 압축 (prefill 직후):** 다 찬 128토큰 block마다 GPU kernel 한 번으로 처리합니다.
    - block 평균을 구해 fp16으로 저장합니다.
    - (x − 평균) / 표준편차를 sub-vector로 나누고, 가장 가까운 codeword 번호(1 byte)를 기록합니다.
3. **decode 중 갱신:** 검증이 끝난 토큰으로 새 block이 다 차면(round당 최대 1개) 그 block을 같은 방식으로 압축합니다. 아직 덜 찬 block의 토큰은 bf16 그대로 둡니다.
4. **draft attention:**
    - 첫 16토큰(sink)과 최근 128토큰은 bf16 KV로 계산합니다.
    - 나머지는 VQ kernel이 code로 codeword를 꺼내 x̂ = codeword × 표준편차 + block 평균으로 복원해 계산합니다. 복원한 값은 메모리에 쓰지 않고 kernel 안에서 바로 씁니다.
    - 두 부분의 결과를 softmax 기준으로 합칩니다.
5. **검증:** target이 bf16 KV로 draft의 토큰들을 한 번에 검증합니다. 그래서 출력은 target과 같습니다.

## 벤치마크

측정은 τ(draft 한 번에 확정되는 토큰 수), kernel 시간, e2e 처리량 세 가지입니다.

| 측정 | 대상 | 설정 |
| --- | --- | --- |
| τ | RULER niah_multikey_3 (32k, 128k), qa_1 (128k), cwe (128k); PG-19 이어쓰기 (128k) | teacher-forced, greedy, task당 prompt 4개, 생성 256토큰, γ 3–20 |
| τ, multi-turn | SCBench repoqa_and_kv (64k); kv, summary, summary_with_needles, choice_eng (128k) | 같은 방식, turn마다 생성 256토큰. 2번째 turn 이후를 주로 봄 |
| kernel 시간 | VQ attention layer 하나 | H200: 32k / 128k × batch 1–8. RTX 4090: 4장 TP의 GPU 한 장 shape, 32k batch 4–16, 128k batch 2 |
| e2e 처리량 | LongBench-Cite gov_report 32k (batch 1 / 4 / 8, 생성 256); PG-19 32k (MagicDec 설정, batch 8 / 16 / 24) | H200 한 장, 같은 코드의 AR 대비 |

- **비교 기준:** AR(같은 harness, FlashInfer attention, CUDA graph). SnapKV-4096 draft는 참고용으로 함께 잽니다.
- **제외:** syn_quote는 자체 합성 task라 결론에 쓰지 않습니다.

## 현재 결과

H200 e2e에서 AR 대비 1.2–1.4배이고, multi-turn task에서는 τ가 SnapKV의 최대 3배입니다. codebook 쪽 추가 이득은 검색형 task에서의 layer별 비트 배분(처리량 +13 %)뿐입니다.

### e2e 처리량 (H200, LongBench-Cite gov_report 32k)

| batch | 생성 길이 | AR (tok/s) | decode만: VQ / SnapKV | prefill·압축 포함: VQ / SnapKV | τ: VQ / SnapKV |
| --- | --- | --- | --- | --- | --- |
| 1 | 256 | 149.1 | 1.22× / 0.98× | 1.07× / 0.98× | 3.63 / 2.72 |
| 4 | 256 | 437.5 | 1.30× / 1.22× | 1.04× / 1.04× | 3.62 / 3.09 |
| 8 | 256 | 608.3 | 1.42× / 1.38× | 1.03× / 1.04× | 3.58 / 3.06 |
| 1 | 512 | 151.8 | 1.20× / 0.95× | 1.10× / 0.97× | 4.58 / 2.71 |
| 4 | 512 | 432.6 | 1.31× / 1.16× | 1.08× / 1.05× | 3.66 / 2.96 |
| 8 | 512 | 610.0 | 1.43× / 1.34× | 1.08× / 1.08× | 3.64 / 2.98 |

prefill·압축 비용까지 넣으면 생성 48–110토큰부터 AR보다 빨라집니다. SnapKV-4096은 같은 harness, 같은 INT4 draft 가중치로 쟀고, 설정은 아래와 같습니다.

| 구분 | SnapKV-4096 (baseline) | VQ draft (본 설정) |
| --- | --- | --- |
| 선택·압축 대상 | 프롬프트에서 layer·KV head마다 4064토큰을 골라 bf16 그대로 둠 | sink와 window를 뺀 모든 토큰을 2 bit VQ로 압축 |
| 고르는 방법 | 프롬프트 마지막 32토큰의 query로 attention 점수를 내고, 5토큰 평균 pooling 후 GQA 그룹 합산, 상위 4064개 | 고르지 않음 (전부 유지) |
| bf16 window | 프롬프트 마지막 32토큰 + 생성된 토큰 전부 | 최근 128토큰 |
| sink | 없음 (선택에 맡김) | 첫 16토큰 bf16 |
| 시작 시 크기 | 4096토큰 (4064 + 32), 생성하면서 늘어남 | 문맥 전체 |

### τ: multi-turn (SCBench, 2번째 turn 이후, γ10)

| task | VQ 2 bit (k-means) | VQ 2 bit (학습, 본 설정) | SnapKV-4096 (참고) |
| --- | --- | --- | --- |
| repoqa_and_kv 64k | 9.32 | 9.81 | 3.79 |
| choice_eng 128k | 5.98 | 6.56 | 2.80 |
| summary 128k | 5.74 | 6.55 | 3.80 |
| summary_with_needles 128k | 5.53 | 5.97 | 3.36 |
| qa_eng 128k | 3.54 | 4.59 | 3.26 |
| kv 128k | 3.87 | 4.56 | 1.49 |
| prefix_suffix 128k | 3.15 | 3.45 | 1.75 |
| vt 128k | 2.88 | 3.80 | 6.71 |

### kernel 시간 (VQ attention, layer당)

| GPU, 조건 | 2 bit (d4 K256) | 1 bit (d8 K256) | 3 bit (d4 K256 + K16) | 병목 |
| --- | --- | --- | --- | --- |
| H200, 128k batch 4 | 152.8 µs | 146.5 µs | 246 µs | 명령어 발행 |
| RTX 4090 4장 TP (GPU 한 장), 32k batch 16 | 84.1 µs | 51.5 µs | 미측정 | DRAM |

H200에서는 비트를 바꿔도 kernel 시간이 거의 같고, 4090에서는 읽는 바이트에 비례합니다. 같은 탐색 예산으로 비교한 후보(K128, K64, d8 2-stage, 1 bit) 중 처리량이 가장 높은 것이 2 bit d4 K256입니다.

### codebook 변형: layer별 비트 배분

수락률을 좌우하는 layer가 소수라서, 비트를 layer마다 다르게 줄 수 있습니다. 상위 8개 layer는 13, 15, 16, 19, 20, 22, 24, 27입니다.

| 변형 | 평균 비트 | τ (같은 비트의 균일 codebook 대비) | 처리량 (H200, 2 bit 균일 대비) |
| --- | --- | --- | --- |
| 상위 8개 layer만 3 bit | 2.25 | SCBench kv +1.75 (γ20), 다른 task ±0.4 | kv +13 %, 다른 task −2 ~ −4 % |
| 상위 16개 layer만 2 bit, 나머지 1 bit | 1.5 | +0.1 ~ +0.9 (γ6); 2 bit 균일보다는 −0.05 ~ −0.4 | SCBench −3 ~ +2 % |

긴 draft(γ20)에서는 비트를 올린 배분의 τ 이득이 커지고(+1.1 ~ +2.7), 비트를 내린 배분의 손실도 커집니다. H200의 최적 γ는 3–6이라 처리량에는 아직 반영되지 않습니다.

## 주의할 점

- τ는 셀당 prompt 4개 기준입니다. codebook을 다시 학습하기만 해도 ±0.2 흔들립니다.
- layer별 배분의 처리량은 측정한 τ와 kernel 시간으로 계산한 값이고, e2e로는 아직 재지 않았습니다.
- VQ draft가 유리한 곳은 문맥 전체를 다시 참조하는 task(multi-turn, 검색형)입니다. 이런 task에서는 SnapKV 대비 τ가 2–3배입니다.

## 이 공유본의 코드 구성

| 경로 | 내용 |
| --- | --- |
| `specrq/attn/` | **attention backend 인터페이스**와 구현 (bf16 전체, SnapKV / StreamingLLM, hybrid, VQ). 새 attention은 backend 클래스 하나를 등록하면 이름(`--configs <name>:<γ>`)으로 바로 실험할 수 있음. VQ kernel 소스는 `specrq/attn/csrc/` |
| `specrq/specdec/` | attention과 무관한 spec-dec loop: model forward, AR / spec round, greedy 검증·수락, 집계(static / all_active), CUDA graph, 시간 측정 |
| `specrq/tau/` | teacher-forced τ 측정 (단일 / multi-turn). draft 이름 → "draft가 보는 KV" 등록표. attention backend의 `reference_kv`를 통해 e2e backend 이름을 그대로 τ에 쓸 수 있음 |
| `specrq/train/` | codebook 학습: K/V 샘플링과 block 평균 정규화, k-means(다단계, 위치 그룹), 품질 지표, layer별·e2e fine-tune, export |
| `specrq/vq/` | VQ codec: 채널 순서, 표준편차·block 평균 정규화, encode / decode, codebook 파일 형식, layer별 배분 |
| `specrq/paths.py`, `configs/` | 모든 경로와 실행 기본값(`defaults.toml`, `presets/`), 탐색 공간 정의(`search_space.toml` / `.md`), spec-dec 평가 규칙(`specdec_rules.md`) |
| `specrq/space`, `specrq/eval` | 탐색 공간 로더·렌더러, 처리량 모델(fast)과 실측(real) 평가 |
| `experiments/26_magicvq/e2e_real.py`, `e2e_vqb.py`, `run_e2e_govreport_h200.sh` | e2e 실행 드라이버 (`PRESET=e11gov2` 또는 `e11pg`) |
| `experiments/50_vq_cbspace/l4.py`, `full_v1.py` | VQ attention kernel 빌드·측정 드라이버와 같은 예산의 schedule 탐색 |
| `experiments/50_vq_cbspace/cb_quality.py`, `export_cb.py`, `mix_cb.py`, `experiments/26_magicvq/rqd_e2e.py`, `rqd_train.py`, `experiments/55_cb_objective/export_h4.py` | codebook 학습·export·layer별 배분 드라이버 (`specrq/train` 위) |
| `experiments/44_vq_pos/bmu_tau.py`, `experiments/26_magicvq/lb_tau.py`, `lb_tasks.py`, `mt_tau.py` | teacher-forced τ 측정 (block 평균 VQ draft, multi-turn) |
| `tools/` | 설정 조회(`cfg.py`), 탐색 공간 md 생성(`space_md.py`), 작업 실행(`run_tmux.sh`) |

- `specrq.eval`(처리량 모델, 실측 요약)은 측정 표(τ, kernel 시간, batch grid, e2e 기록)만 읽습니다. 읽는 위치는 환경 변수 `SPECRQ_RESULTS`로 지정하고, 지정하지 않으면 `<repo>/results`입니다. 이 공유본에는 측정 결과가 들어 있지 않으므로, 자신의 측정 결과 폴더를 같은 구조로 만들어 가리키면 됩니다 (`specrq/eval/README.md`).

나머지 파일(`experiments/25_kvtau`, `39_fi_e2e`, `49_kivi_hopper`, `58_cross_hw`, `63_scbench`, `specrq/kvq`, `specrq/nestkern`, `specrq/dbd/src/datautils.py`)은 위 코드가 불러오는 보조 모듈입니다. 모델·데이터·codebook·출력 경로는 모두 `configs/defaults.toml`의 `[paths]` 한 곳에서 읽습니다(Python은 `specrq/paths.py`, shell은 `tools/cfg.py`). 공유받은 환경에서는 이 섹션만 바꾸거나, 환경 변수 `SR_PATHS_<KEY>`로 덮어쓰면 됩니다. 현재 값은 `python -m specrq.paths`로 확인할 수 있습니다.
