# 방법과 측정 설정

README에서 옮긴 자세한 설명입니다: 모델, codebook 설정, KV 크기, 처리 과정(post-RoPE와 block 평균, 학습 목표), 측정 설정. 결과 표는 [README](../README.md#결과)에 있습니다.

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
