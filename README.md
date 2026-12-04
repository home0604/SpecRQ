# SpecRQ: VQ로 압축한 KV를 draft로 쓰는 self-speculative decoding

Llama-3.1-8B-Instruct에서 draft의 KV cache를 2 bit VQ(d4 K256, codebook은 layer × K/V × KV head마다 하나)로 압축하고, 같은 모델의 bf16 KV로 검증하는 self-speculative decoding 연구의 공유본입니다. KV 크기는 bf16의 약 1/7.5이고, H200 e2e에서 같은 코드의 AR 대비 1.20–1.43배 빠릅니다. 이 저장소에는 attention backend 인터페이스(새 draft attention을 파일 하나로 추가), attention과 무관한 spec-dec loop, teacher-forced τ 측정, codebook 학습, VQ attention kernel과 그 탐색 드라이버가 들어 있습니다. 방법과 측정 설정의 자세한 설명은 [docs/method.md](docs/method.md)에 있습니다.

## 설치

준비물: Linux, NVIDIA GPU(24 GB 이상; RTX 4090 = sm_89, H200 = sm_90에서 확인), conda, `tmux`, CUDA toolkit(nvcc 12.9), `/usr/bin/gcc-11`과 `/usr/bin/g++-11`(VQ kernel 빌드 경로에 고정), 디스크 약 40 GB.

용어:

- **data 폴더:** 입력 번들을 풀고 출력, 로그, 컴파일 캐시가 쌓이는 로컬 디스크 폴더(`paths.data`).
- **host profile:** 서버마다 다른 경로와 설정을 적는 블록(`[hosts.<이름>]`). `configs/defaults.toml` 위에 덮어씁니다.
- **번들(bundle):** codebook, prompt, 작은 학습 데이터, `specrq.eval`이 읽는 측정 표를 담은 tar 파일(약 130 MB). 저장소에는 없고 따로 받습니다(우리 쪽에서는 `tools/share_bundle.sh`로 만듦).

1. **환경과 패키지.** python 3.11, torch 2.4.1+cu121, triton 3.0.0, FlashInfer 0.2.0.post2, transformers 4.46.3입니다. 이 목록은 우리 env에서 뽑은 것이고, 빈 서버에 새로 설치해 본 적은 아직 없습니다. `pip install -e .`는 `specrq` 패키지를 설치합니다. CUDA kernel은 설치할 때 빌드하지 않고, 처음 쓸 때 JIT로 빌드합니다.

    ```bash
    conda env create -f docs/share/environment.yml      # env 이름 specrq (pip 목록: docs/share/requirements.txt)
    conda activate specrq
    pip install -e . --no-deps                           # 또는 pip install -e ".[e2e,data,test]" (의존성까지)
    ```

    INT4 draft 가중치(평가 절 참고)를 쓸 때만 Marlin을 소스에서 빌드합니다. `TORCH_CUDA_ARCH_LIST`는 GPU에 맞춥니다(4090은 8.9, A100은 8.0, H200은 9.0).

    ```bash
    git clone https://github.com/IST-DASLab/marlin <src>/marlin && cd <src>/marlin && git checkout 1f25790
    CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 TORCH_CUDA_ARCH_LIST=8.9 pip install -e . --no-build-isolation
    export MARLIN_SRC=<src>/marlin
    ```

2. **모델.** Llama-3.1-8B-Instruct, revision `0e9e39f249a16976918f6564b8830bc894c89659`입니다. Hugging Face에서 Llama 3.1 사용 승인을 먼저 받아야 합니다. 폴더 이름은 `llama3.1_8b_instruct`로 둡니다.

    ```bash
    huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
      --local-dir <models>/llama3.1_8b_instruct
    ```

3. **번들 풀기.** data 폴더에 풀면 `configs/defaults.toml`이 기대하는 위치에 파일이 놓입니다.

    > **shark 서버 사용자:** 번들은 `/data/lsh/share/specrq_bundle.tar`에 있습니다(풀린 사본은 `/data/lsh/share/specrq_bundle/`). 아래 큰 파일도 shark에 이미 있으므로 새로 만들지 말고 host profile에 경로만 적으세요(모두 읽기 가능).
    > - 모델: `/data/models/llama3.1_8b_instruct`
    > - INT4 draft 가중치: `/data/lsh/ckpts/weightvq/llama31_8b/int4_marlin_gptq_g128_pile128x2048`
    > - codebook 학습용 K/V dump: `/data/lsh/ckpts/magicvq_v6/acts`
    >
    > 출력은 자기 data 폴더에 쓰고, `/data/lsh` 아래에는 쓰지 마세요.

    ```bash
    mkdir -p <data> && tar -xf specrq_bundle.tar -C <data>
    (cd <data> && sha256sum -c --quiet MANIFEST.sha256)
    ```

4. **host profile.** 예시를 복사해 경로를 채웁니다. `configs/hosts.local.toml`은 git이 무시합니다. 블록 이름을 이 서버의 `hostname -s`로 바꾸거나, `myhost`를 그대로 두고 `SR_HOST`를 지정합니다.

    ```bash
    cp configs/hosts.example.toml configs/hosts.local.toml   # paths.data, paths.models, envs.torch_py, host.cuda_home, host.conda_sh 수정
    export SR_HOST=myhost
    export SPECRQ_RESULTS=<data>/results_tables             # specrq.eval이 읽는 측정 표 (번들 안)
    export HF_DATASETS_OFFLINE=1
    PY=$(python tools/cfg.py --get envs.torch_py)
    ```

    새 셸을 열 때마다 위의 `export`와 `PY=`를 다시 합니다. `tools/run_tmux.sh`는 `SR_*`, `SPECRQ_*` 변수를 작업 안으로 넘겨 줍니다(tmux는 호출한 셸의 환경 변수를 넘기지 않습니다).

5. **경로 확인.** 모든 경로가 `<data>`, `<models>` 또는 저장소 아래를 가리켜야 합니다. `"profile"`이 `myhost`(또는 바꾼 이름)인지도 봅니다. `null`이면 host profile이 적용되지 않은 것입니다.

    ```bash
    $PY -m specrq.paths
    $PY tools/cfg.py --dump | grep -A6 '"_meta"'
    ```

## 빠른 시작

1. **self-test (pytest).** `-m "not gpu"`는 GPU 없이 돕니다. 모델이나 번들이 없으면 해당 test는 이유와 함께 SKIP됩니다. GPU test는 VQ attention kernel을 처음 빌드하므로 몇 분 걸립니다. `tools/share_smoke.py [--cpu]`도 같은 test를 돌립니다.

    ```bash
    $PY -m pytest -m "not gpu"                          # config, vq, imports, plug-in, eval, tau, model
    CUDA_VISIBLE_DEVICES=0 $PY -m pytest -m gpu         # kernel 빌드 + selftest, 예제 backend로 quick start
    ```

2. **quick start.** GPU 하나에서 PG-19 prompt 앞 2048토큰으로 AR과 draft 몇 개(γ 3)를 돌립니다. backend는 이름으로 만들어지고(`specrq.attn.make`), 줄마다 tok/s, τ, 그리고 출력이 AR과 처음 달라지는 토큰 위치(`None`이면 같음)가 나옵니다. 검증이 target의 토큰을 고르므로 draft가 틀려도 출력은 바뀌지 않고 τ만 낮아집니다. AR과의 차이는 target의 bf16 near-tie(검증은 γ + 1행, AR은 1행으로 계산) 때문에 생기고, 위치는 실행마다 조금 달라질 수 있습니다(`configs/specdec_rules.md`). 짧은 prompt에 bf16 draft 가중치라서 속도는 동작 확인용입니다.

    ```bash
    CUDA_VISIBLE_DEVICES=0 $PY examples/quickstart.py                       # ar, stream512:3, vqph4o4b128kvL1+r128:3
    CUDA_VISIBLE_DEVICES=0 $PY examples/quickstart.py --attn_module examples/attn_recent.py --configs ar recent512:3
    ```

## 사용 가능한 attention backend

e2e(`--configs <이름>:<γ>`)와 τ(`--drafts <이름>`)에 같은 이름을 씁니다. `ar`을 뺀 나머지는 draft attention이고, target은 항상 bf16 전체 attention으로 검증합니다.

| 이름 | 내용 | 출처 |
| --- | --- | --- |
| `ar`, `full`, `bf16` | target의 bf16 전체 attention (AR 기준, 검증) | |
| `snapkv<W>` | prompt 마지막 32개 query의 attention 점수로 KV head마다 W − 32토큰을 고르고, 마지막 32토큰과 생성 토큰은 그대로 둠 | SnapKV ([arXiv 2404.14469](https://arxiv.org/abs/2404.14469)) |
| `snapkvc<W>` | `snapkv<W>`와 같은 선택이지만, 고른 토큰과 window를 연속 버퍼로 복사해 읽음 (FlashInfer page 64 / 우리 kernel 연속 구간). τ는 `snapkv<W>`와 같음 | 이 연구 (baseline 변형) |
| `w4full` | KV 압축 없음: INT4 draft weight + target의 bf16 KV 그대로 (weight만 양자화한 draft) | baseline |
| `fp8kv[+r<R>]` | target KV의 fp8 (e4m3) 사본을 draft가 읽음 (FlashInfer fp8 decode) | baseline |
| `kvq<b>g<G>+r<R>` | KIVI식 scalar KV 사본 (key 채널별, value 토큰별, 그룹 G, b = 4 / 2 bit), Triton kernel | KIVI ([arXiv 2402.02750](https://arxiv.org/abs/2402.02750)) 방식 baseline |
| `stream<W>` | sink 16토큰 + prompt 마지막 W − 16토큰, 생성 토큰은 계속 추가 (MagicDec의 draft) | StreamingLLM ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)), MagicDec ([arXiv 2408.11049](https://arxiv.org/abs/2408.11049)) |
| `vqp<tag>b128kvL<k>+r<R>` | block 평균 VQ draft. codebook 파일 `cb_<tag>.pt`(d, K, stage 수는 파일에서 읽음), sink 16 + 최근 R토큰 bf16. 보고 설정은 `vqph4o4b128kvL1+r128` | 이 연구 ([docs/method.md](docs/method.md), kernel `specrq/attn/csrc/vqgen_l4.cuh`) |
| `hyb<W>p[L<k>]` | SnapKV로 고른 W토큰은 bf16, 나머지 prompt는 RQ-k code | 이 연구 (이전 형식) |
| `vqpL<k>+r<R>` | 이전 'p' 형식 RQ draft (d8 K256 × k stage) | 이 연구 (이전 형식) |
| `recent<W>` (예제 plug-in) | sink 16 + query까지 최근 W − 16토큰 (sliding window). `examples/attn_recent.py` | 아래 "새 attention backend 추가하기" |

τ에서만 쓰는 이름도 있습니다: `exact`, `evict<W>`(sliding window), `topk<k>`(oracle), `kivi<b>[g<g>][+r<R>]`(KIVI, [arXiv 2402.02750](https://arxiv.org/abs/2402.02750)). 문법은 `specrq/tau/views.py` 머리말에 있습니다.

## 새 attention backend 추가하기

새 draft attention은 파일 하나로 만듭니다. 드라이버나 `specrq`는 고치지 않습니다. 이 파일을 `SR_ATTN_MODULES=<파일>`(여러 개는 `a.py:b.py`) 또는 `--attn_module <파일>`로 드라이버에 넘기면 됩니다. 그러면 드라이버가 인자를 읽기 전에 이 파일을 import하고, 파일 안의 `@register` 클래스가 등록됩니다. 등록한 backend는 내장 backend보다 먼저 이름을 확인합니다. 불러온 파일의 경로와 sha256은 결과 json의 `attn_plugins`에 남습니다.

인터페이스(`specrq/attn/base.py`의 `AttentionBackend`):

- `matches(name)`: 이 클래스가 받을 config 이름인지 (classmethod).
- `build(tc, qlast)`: prefill 뒤 target cache에서 draft 구조를 만듭니다(선택, 압축). 시간은 "compress"로 잽니다.
- `on_reset()`: 반복 측정마다 build 직후 상태로 되돌립니다.
- `on_round(st, gamma)`: round마다 수락 뒤 할 일(예: 다 찬 block 압축). 할 일이 없으면 `None`을 돌려줍니다.
- `step(M, m0, plan)`: attention 호출 지점 하나(`Step`)를 만듭니다. `Step._prep()`은 graph 안에서 위치 범위를 정하고, `Step.attend(qkv, l)`은 layer `l`의 attention 출력을 돌려줍니다. kernel은 `specrq.attn.kern`(`append_kv`, `bf_partial`, `combine`)을 씁니다.
- `nv_max(st)`: query 하나가 읽는 최대 (bf16 key 수, VQ key 수). split 후보를 정하는 데 씁니다.
- `tune(M, timeit)`: kernel 분할(plan)을 고릅니다. 기본 구현으로 충분합니다.
- `free()`, `memory_bytes()`, `describe()`: 정리, 메모리 기록, 설명.
- `reference_kv(name)`: τ에서 이 draft가 보는 KV. τ draft 이름(예: `"evict512"`)이나 등록된 τ view의 spec dict를 돌려줍니다 (classmethod).

순서:

1. 예제를 복사하고 이름을 바꿉니다. 클래스 이름, `matches`의 이름 규칙, `build`와 `attend`를 고칩니다. 이름은 τ 문법의 접두어(`exact`, `snapkv`, `topk`, `evict`, `kivi`, `hyb`, `vq`)로 시작하지 않게 짓습니다. 그런 이름은 τ에서 τ 문법이 먼저 해석합니다.

    ```bash
    cp examples/attn_recent.py examples/attn_mine.py
    ```

    아래 2, 3단계 명령은 복사한 그대로(`recent512`, `recentv512`)도 돕니다. 이름을 바꿨다면 `--configs`와 `--drafts`의 이름도 바꿉니다.

2. e2e로 잽니다. τ와 tok/s, 그리고 출력이 AR과 처음 달라지는 위치(json의 `first_divergence_vs_ar`)를 봅니다. draft가 틀리면 τ가 낮아집니다. 결과는 `<data>/results_accept/magicvq/e2e_real/run_mine_pg19_ctx8192_B1.json`에 남습니다.

    ```bash
    SR_ATTN_MODULES=examples/attn_mine.py tools/run_tmux.sh mine_e2e 0 specrq -- $PY -m torch.distributed.run \
      --standalone --nproc_per_node 1 benchmarks/e2e_throughput.py --task pg19 --ctx 8192 --B 1 --gen 64 --reps 3 \
      --tag mine --accounting all_active --soft_rep_check --configs ar stream512:3 recent512:3
    ```

3. τ를 잽니다. 결과는 `<data>/results_accept/magicvq/lb/tau_mine_e2e:pg19_ctx8192.json`이고, 로그 끝의 `AGG` 줄에 draft별 τ가 나옵니다.

    ```bash
    tools/run_tmux.sh mine_tau 0 specrq -- $PY benchmarks/tau.py --attn_module examples/attn_mine.py --ctx 8192 \
      --tasks e2e:pg19 --n 1 --G 10 --gen 64 --min_gen 32 --run mine --drafts evict512 recent512 recentv512
    ```

**τ view가 필요한 경우.** τ는 e2e kernel을 쓰지 않습니다. `reference_kv`가 알려 주는 "draft가 보는 KV"를 fp32로 계산합니다. 새 draft가 읽는 위치와 값이 기존 τ view(`exact`, `evict`, `snapkv`, `topk`, `vq`, `kivi`, `hyb`) 중 하나와 정확히 같으면 그 이름을 돌려주면 됩니다(예제의 `recent<W>` → `evict<W>`). 같은 것이 없으면 `specrq.tau.views.View`를 상속해 `reference_kv(lc, ctx)`를 쓰고 `register_view(kind, cls)`로 등록합니다. 예제의 `RecentView`(`recentv<W>`)가 그 방법을 보여 줍니다. 이 view는 `evict<W>`와 같은 위치를 읽으므로 τ가 같아야 하고, `tests/test_plugins.py`가 이를 확인합니다. 새 view kind의 τ 결과 json에서 `kv_tokens_equiv`(draft가 읽는 KV 양)는 아직 문맥 전체(bf16)로 기록됩니다. 압축된 KV처럼 layer마다 한 번 계산해 여러 draft가 나눠 쓰는 값은 `group`과 `CONTEXTS`로 만듭니다(`views.py` 머리말 참고).

**VQ kernel 탐색과의 관계.** kernel 탐색 드라이버(`benchmarks/kernel_search.py` = `experiments/50_vq_cbspace/l4.py`)는 backend 밖에 있습니다. 탐색으로 고른 kernel key는 e2e에 `--vqb_key KEY`(또는 template마다 `--vqb_key d4K256=KEY`)로 넘깁니다. 새 backend가 자기 kernel을 쓴다면 소스는 그 파일 옆에 두고, 첫 사용 때 빌드하면 됩니다(`specrq/attn/vqb.py`의 빌드 방식 참고).

## 평가

측정은 e2e 처리량과 τ(draft 한 번에 확정되는 토큰 수) 두 가지입니다. 정의와 규칙은 `configs/specdec_rules.md`에 있습니다. 다른 프로세스가 없는 GPU를 쓰고, `0`은 GPU 번호입니다.

**e2e 처리량.** 8k PG-19 prompt 1개(batch 1)로 64토큰을 생성하고, AR, SnapKV-4096, VQ 2 bit draft(γ 3)를 같은 프로세스에서 잽니다. draft 가중치는 bf16입니다. 결과는 `<data>/results_accept/magicvq/e2e_real/run_quick_pg19_ctx8192_B1.json`, 로그는 `<data>/logs/quick_e2e.log`에 남습니다.

```bash
tools/run_tmux.sh quick_e2e 0 specrq -- $PY -m torch.distributed.run --standalone --nproc_per_node 1 \
  benchmarks/e2e_throughput.py --task pg19 --ctx 8192 --B 1 --gen 64 --reps 3 --tag quick \
  --accounting all_active --soft_rep_check --fuse --bf16_attn fi --bf16_wave_chunks --verify_tile fix \
  --draft_stages 3 --verify_stages 3 --configs ar snapkv4096:3 vqph4o4b128kvL1+r128:3
tail -f <data>/logs/quick_e2e.log
```

로그 끝에 `[vqb] selftest PASS`가 나오고, 설정마다 `[ar] .. tok/s`, `[vqph4o4b128kvL1+r128:3] all_active .. tok/s, .. tau ..` 줄이 나오면 됩니다. 8k 문맥, batch 1, bf16 draft 가중치에서는 VQ draft가 AR보다 빠르지 않습니다(RTX 4090에서 AR 56 tok/s, VQ 52 tok/s). 보고한 처리량은 32k 이상, INT4 draft 가중치, H200에서 잰 값입니다.

**τ.** 같은 prompt에서 target이 64토큰을 생성한 뒤 draft별 τ(γ 1–10)를 teacher-forced로 잽니다. 결과는 `<data>/results_accept/magicvq/lb/tau_quick_e2e:pg19_ctx8192.json`이고, 로그 끝 `AGG` 줄에 집계가 나옵니다(RTX 4090에서 1분 이내). multi-turn은 `--multiturn <SCBench prompt 파일 또는 이름> --ctx 131072`입니다(prompt는 `e2e_real/scbench/`).

```bash
tools/run_tmux.sh quick_tau 0 specrq -- $PY benchmarks/tau.py --ctx 8192 \
  --tasks e2e:pg19 --n 1 --G 10 --gen 64 --min_gen 32 --run quick --drafts snapkv4096 vqph4o4b128kvL1+r128
```

FlashInfer 0.2.0은 JIT 로그를 `~/.cache/flashinfer/`에 씁니다. 이 경로는 설정으로 바꿀 수 없습니다.

**INT4 draft 가중치 (선택).** 보고한 e2e 수치는 draft linear를 Marlin INT4(GPTQ, group 128)로 돌린 것입니다. 이 파일(3.4 GB)은 번들에 없으므로 직접 만듭니다. GPTQ 보정 데이터로 pile-val(`mit-han-lab/pile-val-backup`의 `val.jsonl`)이 필요하고, GPU에서 약 10분 걸립니다.

```bash
W4=$($PY tools/cfg.py --get paths.w4)
SPECRQ_PILE_VAL_JSONL=<pile-val>/val.jsonl $PY experiments/13_int4_marlin/gptq_marlin.py --save $W4
```

- e2e: 위 명령에 `--draft_w4 $W4 --draft_fp16`를 더합니다. H200에서는 `MV_MARLIN_TILE=64,256`도 줍니다.
- τ: dense fp16 사본을 만들고 draft 이름에 `@w4`를 붙입니다.

```bash
$PY experiments/26_magicvq/v12_w4.py --prep_int4 $W4/marlin_linears.pt $W4/int4_dense_fp16.safetensors
V12_WSRC="w4=$W4/int4_dense_fp16.safetensors" $PY benchmarks/tau.py ... --drafts vqph4o4b128kvL1+r128@w4
```

**우리 측정 묶음.** `experiments/26_magicvq/run_e2e_govreport_h200.sh`(`PRESET=e11gov2`/`e11pg`)는 우리 측정용 runner입니다. 기본 flag에 공유본에 없는 kernel(`--vq_attn mma`)과 요약·검사 스크립트가 들어 있어, 공유본에서는 그대로 돌지 않습니다. 처리량 모델은 `$PY -m specrq.eval fast ...`입니다(`specrq/eval/README.md`).

## Codebook 학습

단계마다 기존 드라이버를 `benchmarks/train_codebook.py <단계>`로 부릅니다. `$PY benchmarks/train_codebook.py --help`가 단계 목록을, `<단계> --help`가 그 드라이버의 인자를 보여 줍니다. 학습 목표와 데이터는 [docs/method.md](docs/method.md)에 있습니다.

| 단계 | 드라이버 | 내용 |
| --- | --- | --- |
| `collect` | `experiments/26_magicvq/rqd_collect.py` | k-means용 K/V activation dump(41 GB). PG-19 test parquet(`paths.pg19`), pile-val, LongBench(`paths.longbench`) 필요 |
| `kmeans` | `experiments/50_vq_cbspace/cb_quality.py` | k-means codebook + attention 출력 오차 |
| `export` | `experiments/50_vq_cbspace/export_cb.py` | k-means codebook → codebook 파일 |
| `finetune` | `experiments/26_magicvq/rqd_e2e.py` | e2e(total variation) fine-tune. token sequence `seqs_T8192.pt`는 번들에 있음 |
| `export_ft` | `experiments/55_cb_objective/export_h4.py` | fine-tune한 codebook → codebook 파일 |
| `mix` | `experiments/50_vq_cbspace/mix_cb.py` | 두 codebook 파일의 layer별 조합 |

```bash
SPECRQ_PILE_VAL_JSONL=<pile-val>/val.jsonl $PY benchmarks/train_codebook.py collect --n_pg19 11 --n_pile 4 --n_wiki 4
```

`cb_h4o4`(보고 설정)를 만든 인자는 번들의 `cb_train_h4o4.json`에 있습니다.

## Kernel 탐색

`benchmarks/kernel_search.py`(= `experiments/50_vq_cbspace/l4.py`)는 VQ attention kernel을 설정마다 빌드하고, fp32 기준과 정확도를 비교한 뒤 시간을 잽니다. `benchmarks/kernel_search.py full_v1 ...`은 같은 예산으로 넓게 탐색하는 절차(`full_v1.py`)입니다. 빈 GPU가 필요합니다. 고른 key는 e2e에 `--vqb_key`로 넘깁니다. 기본 key는 `configs/defaults.toml`의 `[kernel.sm_<cc>]`에 있습니다.

## 결과

### A100 (40GB 1장, 코스웍 실험 E13, 2026-12-04)

gov_report, 생성 256토큰, INT4 draft weight, all-active 집계, 설정마다 최선 γ, prompt 묶음 합산. AR 대비 처리량:

| batch | 16k: VQ / SnapKV-4096 / StreamingLLM-512 | 32k | 64k |
| --- | --- | --- | --- |
| 1 | 1.52 / 1.38 / 1.20 | 1.59 / 1.44 / 1.30 | 1.57 / 1.34 / 1.33 |
| 2 | 1.54 / 1.38 / 1.24 | 1.63 / 1.46 / 1.38 | 1.68 / 1.42 / 1.48 |
| 4 | 1.64 / 1.42 / 1.31 | 1.72 / 1.55 / 1.49 | 메모리 부족 |

- 모든 문맥 길이·batch·prompt 묶음에서 VQ가 SnapKV보다 1.08–1.22배, StreamingLLM보다 1.13–1.33배 빠릅니다. 이득은 τ에서 오고, draft step은 VQ가 더 깁니다.
- codebook마다 최적 kernel 설정(smem 복제본 수)이 다르고, 잘못 고르면 kernel이 최대 1.38배 느려집니다. kernel을 codebook과 무관하게 먼저 정하고 남는 smem을 복제본으로 채우면(VQ-LLM 방식) 32k B4에서 VQ가 SnapKV보다 느려집니다(0.97–0.98배). 함께 고르면 1.03–1.07배입니다.
- kernel만 보면 d4 K64가 가장 빠르지만, e2e는 τ가 높은 d4 K256(2 bit)이 이깁니다. 학습(e2e TV fine-tune)은 같은 kernel 비용에서 held-out TV를 29–39 % 줄입니다.
- 64k는 gov_report 문서가 2개뿐이고, 문맥이 길수록 VQ 이득이 커지는 추세는 이 범위에서 보이지 않았습니다.

**baseline 구현별로 나눈 비교 (32k, 2026-12-04).** AR과 SnapKV·StreamingLLM의 bf16 attention을 우리 kernel만 / FlashInfer 0.2.0만으로 따로 재고, SnapKV는 기존 배치(index로 모아 읽기)와 연속 버퍼(`snapkvc`) 두 가지를 쟀습니다. AR은 FlashInfer가 1–3 % 빠르고, SnapKV draft는 우리 kernel이 빠릅니다(FlashInfer draft는 round마다 plan을 다시 세움). 가장 빠른 SnapKV는 "연속 버퍼 + 우리 kernel"입니다.

| shape | 최선 VQ / 가장 빠른 SnapKV | 최선 VQ / StreamingLLM-512 | VQ ×AR (FlashInfer AR 기준) |
| --- | --- | --- | --- |
| 32k B1 | 1.12–1.16 | 1.21–1.25 | 1.57–1.59 |
| 32k B4 | 1.08–1.10 | 1.14–1.16 | 1.70–1.72 |

**KV bit에 따른 draft 비교 (32k, AR 대비, 각자 최선 γ, 2 prompt 묶음 평균).** 모두 같은 INT4 draft weight입니다.

| draft | batch 1 | batch 4 |
| --- | --- | --- |
| VQ 2 bit (공동 선택 kernel, 학습 codebook) | 1.58 | 1.71 |
| KV 압축 없음 (`w4full`) | 1.52 | 1.23 |
| fp8 KV | 1.63 | 메모리 부족 |
| INT4 KV (KIVI식, 그룹 32) | 1.62 | 메모리 부족 |
| INT2 KV (KIVI식, 그룹 32) | 1.51 | 1.24 |
| SnapKV-4096 / StreamingLLM-512 | 1.39 / 1.28 | 1.57 / 1.48 |

batch 1에서는 거의 원본에 가까운 KV(fp8, INT4)가 VQ와 비슷하거나 빠르고, batch 4에서는 압축하지 않은 KV와 INT2가 크게 느려지며 fp8·INT4 사본은 A100 40GB에 들어가지 않습니다. vLLM·FlashInfer에는 INT2/INT4 KV kernel이 없어 scalar baseline은 모두 자체 구현입니다.

범위는 prompt 묶음 2개의 최소–최대입니다. 위 문맥 길이 표는 "step마다 둘 중 빠른 쪽"으로 잰 값이라 이 표와 1–3 % 다를 수 있습니다.

### H200 (이전 측정)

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

### 주의할 점

- τ는 셀당 prompt 4개 기준입니다. codebook을 다시 학습하기만 해도 ±0.2 흔들립니다.
- layer별 배분의 처리량은 측정한 τ와 kernel 시간으로 계산한 값이고, e2e로는 아직 재지 않았습니다.
- VQ draft가 유리한 곳은 문맥 전체를 다시 참조하는 task(multi-turn, 검색형)입니다. 이런 task에서는 SnapKV 대비 τ가 2–3배입니다.

- 측정 설정(task, batch, GPU)은 [docs/method.md](docs/method.md#벤치마크)에 있습니다.

## 저장소 구성

```
pyproject.toml          pip install -e . (specrq 패키지; kernel은 처음 쓸 때 JIT 빌드)
specrq/                 framework 패키지 (아래 표)
examples/               quickstart.py (이름으로 backend 만들기 + spec-dec 몇 round), attn_recent.py (plug-in 예제)
benchmarks/             안정된 이름의 얇은 실행 파일: e2e_throughput.py, tau.py, train_codebook.py, kernel_search.py
tests/                  pytest (marker: gpu / model / bundle)
configs/                경로와 실행 기본값, preset, 탐색 공간, spec-dec 평가 규칙
docs/                   method.md (방법과 측정 설정), environment.yml / requirements.txt
experiments/            실제 드라이버 (benchmarks/가 부름; 옛 명령도 그대로 동작)
tools/                  cfg.py, run_tmux.sh, jobs.sh, share_smoke.py (pytest 실행), share_bundle.sh, build_share.sh
```

| 경로 | 내용 |
| --- | --- |
| `specrq/attn/` | attention backend 인터페이스(`base.py`), 등록표와 plug-in 불러오기(`__init__.py`: `register`, `make`, `load_plugins`), 구현(bf16 전체, SnapKV / StreamingLLM, hybrid, VQ), kernel(`kern.py`, `csrc/`) |
| `specrq/specdec/` | attention과 무관한 spec-dec loop: model forward, AR / spec round, greedy 검증·수락, 집계(static / all_active), CUDA graph, 시간 측정 |
| `specrq/tau/` | teacher-forced τ 측정(단일 / multi-turn). draft 이름 → "draft가 보는 KV"(view) 등록표. backend의 `reference_kv`로 e2e 이름을 그대로 τ에 씀 |
| `specrq/train/` | codebook 학습: K/V 샘플링과 block 평균 정규화, k-means, 품질 지표, layer별·e2e fine-tune, export |
| `specrq/vq/` | VQ codec: 채널 순서, 표준편차·block 평균 정규화, encode / decode, codebook 파일 형식, layer별 배분 |
| `specrq/paths.py`, `configs/` | 모든 경로와 실행 기본값(`defaults.toml`, `presets/`), 탐색 공간(`search_space.toml` / `.md`), 평가 규칙(`specdec_rules.md`) |
| `specrq/space`, `specrq/eval` | 탐색 공간 로더·렌더러, 처리량 모델(fast)과 실측(real) 평가 |
| `experiments/26_magicvq/e2e_real.py`, `e2e_vqb.py` | e2e 드라이버 (`benchmarks/e2e_throughput.py`) |
| `experiments/44_vq_pos/bmu_tau.py`, `experiments/26_magicvq/lb_tau.py`, `lb_tasks.py`, `mt_tau.py`, `tau_eval.py` | τ 드라이버 (`benchmarks/tau.py`) |
| `experiments/50_vq_cbspace/`, `experiments/26_magicvq/rqd_*.py`, `experiments/55_cb_objective/export_h4.py` | codebook 학습과 kernel 탐색 드라이버 (`benchmarks/train_codebook.py`, `kernel_search.py`) |

- 모델·데이터·codebook·출력 경로는 모두 `configs/defaults.toml`의 `[paths]`에서 읽습니다(Python은 `specrq/paths.py`, shell은 `tools/cfg.py`). 이 섹션만 바꾸거나 환경 변수 `SR_PATHS_<KEY>`로 덮어씁니다.
- `specrq.eval`은 측정 표만 읽습니다. 위치는 `SPECRQ_RESULTS`(기본 `<repo>/results`)이고, 공유본에는 번들의 `results_tables`로 들어 있습니다(`specrq/eval/README.md`).
- 나머지 파일(`experiments/25_kvtau`, `39_fi_e2e`, `49_kivi_hopper`, `58_cross_hw`, `63_scbench`, `specrq/kvq`, `specrq/nestkern`, `specrq/dbd/src/datautils.py`)은 위 코드가 불러오는 보조 모듈입니다.

## 인용과 감사

이 연구는 아래 작업 위에 있습니다.

- **MagicDec** ([arXiv 2408.11049](https://arxiv.org/abs/2408.11049)): 긴 문맥 self-speculative decoding, StreamingLLM draft와 batch 계산 방식(all_active).
- **QuantSpec** ([arXiv 2502.10424](https://arxiv.org/abs/2502.10424)): 양자화한 KV와 가중치를 쓰는 self-speculative draft.
- **VQ-LLM** ([arXiv 2503.02236](https://arxiv.org/abs/2503.02236)): VQ를 쓰는 LLM 추론 kernel. 우리 kernel은 이것과 같지 않습니다.
- **SnapKV** ([arXiv 2404.14469](https://arxiv.org/abs/2404.14469)), **StreamingLLM** ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)), **KIVI** ([arXiv 2402.02750](https://arxiv.org/abs/2402.02750)): 비교 draft.
- **FlashInfer** ([arXiv 2501.01005](https://arxiv.org/abs/2501.01005)): AR 기준과 bf16 draft의 attention.
- **Marlin** ([github](https://github.com/IST-DASLab/marlin)): INT4 draft 가중치 kernel.
- **AQLM / Drop-by-Drop** ([AQLM, arXiv 2401.06118](https://arxiv.org/abs/2401.06118)): additive codebook 학습 코드. 일부(`specrq/dbd/src/datautils.py`)를 Apache-2.0 `specrq/dbd/LICENSE`와 함께 포함합니다.
