# DW-1 Makefile: удобные обёртки. Работает и без make: смотри README.md
PY ?= python
PYTHONPATH := src

help: ## список команд
	@echo "DW-1: make venv | install | demo | test | lint | eval | attacks | report | data"

venv:
	$(PY) -m venv .venv
	.venv/Scripts/python -m pip install -U pip

install:
	.venv/Scripts/pip install -e ".[dev,api,images]"

demo:
	PYTHONPATH=src $(PY) -m dw1 tests/fixtures/sample.eml

smoke:
	$(PY) scripts/smoke.py

test:
	PYTHONPATH=src $(PY) -m pytest

lint:
	PYTHONPATH=src $(PY) -m ruff check src tests
	PYTHONPATH=src $(PY) -m mypy src

eval:
ifeq ($(ABLA_CURVATURE),1)
	PYTHONPATH=src $(PY) scripts/evaluate_sprint7_curvature.py --scores "$(CURVATURE_SCORES)" --benchmark "$(CURVATURE_BENCH)" --models "$(CURVATURE_MODELS)" --out "$(CURVATURE_OUT)"
else ifeq ($(HUMAN_GOLD),1)
	$(if $(and $(strip $(REVIEW_PACKAGE)),$(strip $(EMBEDDINGS)),$(strip $(ANNOTATIONS)),$(strip $(REVIEWERS))),,$(error HUMAN_GOLD=1 requires REVIEW_PACKAGE, EMBEDDINGS, ANNOTATIONS and REVIEWERS))
	PYTHONPATH=src $(PY) -m dw1.eval.campaign_review --human-gold --package "$(REVIEW_PACKAGE)" --embeddings "$(EMBEDDINGS)" --annotations "$(ANNOTATIONS)" --reviewers $(REVIEWERS) $(if $(ADJUDICATED_BY),--adjudicated-by "$(ADJUDICATED_BY)") $(if $(ADJUDICATION_RECORD),--adjudication-record "$(ADJUDICATION_RECORD)") --out "$(EVAL_OUT)" --report "$(CAMPAIGN_REPORT)"
else ifeq ($(DATA_AUDIT),1)
	$(PY) scripts/evaluate_sprint7_data.py $(foreach path,$(DATA_RAW_ROOTS),--raw-root "$(path)")
else ifeq ($(ATTACKS_V2),1)
	PYTHONPATH=src $(PY) -m dw1.eval.attacks_v2 --predictions "$(ATTACK_PREDICTIONS)" --out "$(ATTACK_EVAL_OUT)"
else ifeq ($(QR),1)
	$(PY) scripts/validate_qr.py
else ifeq ($(IMAGES_V3),1)
	$(PY) scripts/images_v3.py --predictions "$(IMAGE_V3_PREDICTIONS)" --baseline "$(IMAGE_V3_BASELINE)" --out "$(IMAGE_V3_OUT)"
else ifeq ($(IMAGES_V2),1)
	$(PY) scripts/images_v2.py --predictions "$(IMAGE_PREDICTIONS)" --out "$(IMAGE_EVAL_OUT)"
else ifeq ($(VISUAL_V2),1)
	$(PY) scripts/validate_sprint5.py --out "$(VISUAL_EVAL_OUT)"
else ifeq ($(RU_CPU),7)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_surprisal.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --causal-dir "$(RU_V5_CAUSAL)" --expanded "$(RU_V5_EXPANDED_OUT)" --lexical "$(RU_V5_LEXICAL_OUT)" --seen $(RU_V5_PRIOR_RUNS) --reserve-only --out "$(RU_V5_SURPRISAL_RESERVATION)"
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_lexical.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --expanded "$(RU_V5_EXPANDED_OUT)" --embeddings "$(RU_V5_EMBEDDINGS_OUT)" --seen $(RU_V5_PRIOR_RUNS) "$(RU_V5_LEXICAL_OUT)" "$(RU_V5_SURPRISAL_RESERVATION)" --train-per-class 55000 --test-per-class 2000 --seed 20261217 --out "$(RU_V5_LEXICAL_LARGE_OUT)"
else ifeq ($(RU_CPU),6)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_surprisal.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --causal-dir "$(RU_V5_CAUSAL)" --expanded "$(RU_V5_EXPANDED_OUT)" --lexical "$(RU_V5_LEXICAL_OUT)" --seen $(RU_V5_PRIOR_RUNS) --out "$(RU_V5_SURPRISAL_OUT)"
else ifeq ($(RU_CPU),5)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_lexical.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --expanded "$(RU_V5_EXPANDED_OUT)" --embeddings "$(RU_V5_EMBEDDINGS_OUT)" --seen $(RU_V5_PRIOR_RUNS) --out "$(RU_V5_LEXICAL_OUT)"
else ifeq ($(RU_CPU),4)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_profiles.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --previous "$(RU_V5_OUT)" --expanded "$(RU_V5_EXPANDED_OUT)" --embeddings "$(RU_V5_EMBEDDINGS_OUT)" --out "$(RU_V5_PROFILES_OUT)"
else ifeq ($(RU_CPU),3)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_embeddings.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --previous "$(RU_V5_OUT)" --expanded "$(RU_V5_EXPANDED_OUT)" --out "$(RU_V5_EMBEDDINGS_OUT)"
else ifeq ($(RU_CPU),2)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_coat_expanded.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --previous "$(RU_V5_OUT)" --out "$(RU_V5_EXPANDED_OUT)"
else ifeq ($(RU_CPU),1)
	PYTHONPATH=src $(PY) scripts/evaluate_ru_v5_cpu.py --raw "$(RU_V5_RAW)" --model-dir "$(RU_V5_MODEL)" --out "$(RU_V5_OUT)"
else
ifeq ($(REVIEW_PACKAGE),)
ifeq ($(LLM),6)
	PYTHONPATH=src $(PY) scripts/evaluate_sprint6_ru.py $(if $(RUBERT),--with-rubert,)
else ifeq ($(LLM),5)
	PYTHONPATH=src $(PY) scripts/evaluate_sprint5_ru.py
else ifeq ($(LLM),4)
	PYTHONPATH=src $(PY) scripts/evaluate_sprint4_ru.py
else ifeq ($(LLM),1)
	PYTHONPATH=src $(PY) scripts/evaluate_sprint3_llm.py
else
	$(if $(CAMPAIGNS),$(PY) -m dw1.eval.campaigns --campaigns $(CAMPAIGNS) --annotations $(ANNOTATIONS) --out data/runs/$(RUN),$(PY) -m dw1.eval.harness --run $(RUN))
endif
else
	$(PY) -m dw1.eval.campaign_review --package "$(REVIEW_PACKAGE)" --embeddings "$(EMBEDDINGS)" --annotations "$(ANNOTATIONS)" --reviewers $(REVIEWERS) $(if $(ADJUDICATED_BY),--adjudicated-by "$(ADJUDICATED_BY)") $(if $(filter 1,$(HUMAN_GOLD)),--human-gold) $(if $(ADJUDICATION_RECORD),--adjudication-record "$(ADJUDICATION_RECORD)") --out "$(EVAL_OUT)" --report "$(CAMPAIGN_REPORT)"
endif
endif

EVAL_OUT ?= $(if $(filter 1,$(HUMAN_GOLD)),data/runs/sprint4/campaigns/human-eval,data/runs/sprint3/campaigns/eval)
CURVATURE_SCORES ?= data/runs/sprint3/email_scores.parquet
CURVATURE_BENCH ?= data/sprint2/bench_licensed.zip
CURVATURE_MODELS ?= data/runs/sprint7/models/models.json
CURVATURE_OUT ?= data/runs/sprint7/curvature
RU_V5_RAW ?= data/raw/coat
RU_V5_MODEL ?= data/models/ru-v5
RU_V5_OUT ?= data/runs/ru-v5/cpu-evaluation
RU_V5_EXPANDED_OUT ?= data/runs/ru-v5/coat-expanded
RU_V5_EMBEDDINGS_OUT ?= data/runs/ru-v5/coat-embeddings
RU_V5_PROFILES_OUT ?= data/runs/ru-v5/coat-profiles
RU_V5_LEXICAL_OUT ?= data/runs/ru-v5/coat-lexical
RU_V5_SURPRISAL_OUT ?= data/runs/ru-v5/coat-surprisal
RU_V5_SURPRISAL_RESERVATION ?= data/runs/ru-v5/surprisal-holdout-reservation
RU_V5_LEXICAL_LARGE_OUT ?= data/runs/ru-v5/coat-lexical-large
RU_V5_CAUSAL ?= data/models/rugpt3small
RU_V5_PRIOR_RUNS = "$(RU_V5_OUT)" "$(RU_V5_EXPANDED_OUT)" "$(RU_V5_EMBEDDINGS_OUT)" "$(RU_V5_PROFILES_OUT)"
IMAGE_PREDICTIONS ?= data/runs/sprint5/images/predictions.parquet
IMAGE_V3_PREDICTIONS ?= data/runs/sprint6/images/predictions.parquet
IMAGE_V3_BASELINE ?= data/runs/sprint5/images/predictions.parquet
IMAGE_V3_OUT ?= data/runs/sprint6/images
IMAGE_EVAL_OUT ?= data/runs/sprint5/images
VISUAL_EVAL_OUT ?= data/runs/sprint5/validation
CAMPAIGN_REPORT ?= $(if $(filter 1,$(HUMAN_GOLD)),docs/notes/sprint4-human-bcubed.md,docs/notes/sprint3-campaigns.md)

attacks:
	$(PY) scripts/attacks.py --benchmark data/sprint2/bench --out data/runs/sprint2/attacks

ATTACK_BENCHMARK ?= data/sprint2/bench
ATTACK_PACKAGE ?= data/runs/sprint4/attacks/package
ATTACK_PREDICTIONS ?= data/runs/sprint4/attacks/scored/predictions.parquet
ATTACK_EVAL_OUT ?= data/runs/sprint4/attacks/eval
ATTACK_MODELS ?= data/runs/sprint4/attacks/models.json
ATTACK_PROVENANCE ?= data/runs/sprint4/attacks/provenance.json
ATTACK_SCORED_OUT ?= data/runs/sprint4/attacks/scored

attacks-v2-plan:
	$(PY) scripts/attacks_v2.py plan --benchmark "$(ATTACK_BENCHMARK)" --models "$(ATTACK_MODELS)"

attacks-v2-prepare:
	$(PY) scripts/attacks_v2.py prepare --benchmark "$(ATTACK_BENCHMARK)" --provenance "$(ATTACK_PROVENANCE)" --out "$(ATTACK_PACKAGE)"

attacks-v2-score:
	$(PY) scripts/attacks_v2.py score --package "$(ATTACK_PACKAGE)" --external "$(ATTACK_EXTERNAL)" --models "$(ATTACK_MODELS)" --semantic-review "$(ATTACK_SEMANTIC_REVIEW)" --out "$(ATTACK_SCORED_OUT)"

report:
	PYTHONPATH=src $(PY) -m dw1.eval.report --run $(RUN)

data:
	PYTHONPATH=src $(PY) scripts/fetch_datasets.py --plan

# Внешние LLM-скоры не вычисляются на локальном Mac: здесь только подготовка и калибровка.
llm-data:
	PYTHONPATH=src $(PY) scripts/prepare_llm_benchmark.py

llm-eval:
	PYTHONPATH=src $(PY) -m dw1.eval.llm_calibration

# Frozen real top-50 population; local commands do not import torch.
campaign-review:
	$(PY) -m dw1.campaigns.review --campaigns "$(CAMPAIGNS)" --documents "$(DOCUMENTS)" --provenance "$(PROVENANCE)" --out data/runs/sprint3/campaigns/review

campaign-eval:
	$(PY) -m dw1.eval.campaign_review --package data/runs/sprint3/campaigns/review --embeddings "$(EMBEDDINGS)" --annotations "$(ANNOTATIONS)" --reviewers $(REVIEWERS) $(if $(ADJUDICATED_BY),--adjudicated-by "$(ADJUDICATED_BY)") --out data/runs/sprint3/campaigns/eval --report docs/notes/sprint3-campaigns.md

# Private packet: never add the generated HTML/ZIP with email bodies to public Git.
HUMAN_PACKET_OUT ?= data/runs/sprint4/human-review
HUMAN_REVIEWERS ?= 3
HUMAN_SPRINT ?= 4
human-review:
	PYTHONPATH=src $(PY) -m dw1.campaigns.human_review --package "$(REVIEW_PACKAGE)" --out "$(HUMAN_PACKET_OUT)" --reviewers $(HUMAN_REVIEWERS) --sprint $(HUMAN_SPRINT)
