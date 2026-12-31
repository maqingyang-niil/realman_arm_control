.DEFAULT_GOAL := help

TASK ?= RealmanArmControl-Reach-ECO65
DEVICE ?= cpu
NUM_ENVS ?= 96
ITERATIONS ?= 150
EXPERIMENT_NAME ?= eco65_reach_finetune
INIT_CHECKPOINT ?= logs/dagger/eco65/round_02/best.pt
TRAIN_VIZ ?= none
PLAY_ENVS ?= 1
PLAY_VIZ ?= newton
PLAY_SEED ?= 123
PLAY_STD ?= 0
PLAY_LOOP ?= 0
CHECKPOINT ?= latest
CHECK_STEPS ?= 1000
TENSORBOARD_PORT ?= 6006

# Accept convenient CPU/GPU aliases while also allowing explicit CUDA indices.
ifneq ($(filter gpu GPU cuda CUDA,$(DEVICE)),)
RUN_DEVICE := cuda:0
else ifneq ($(filter cpu CPU,$(DEVICE)),)
RUN_DEVICE := cpu
else
RUN_DEVICE := $(DEVICE)
endif

ISAACLAB := uv run isaaclab

.PHONY: help train resume play zero tensorboard

help:
	@echo "Available targets:"
	@echo "  make train                         Fine-tune the DAgger actor with PPO"
	@echo "  make resume                        Continue PPO fine-tuning from the latest checkpoint"
	@echo "  make play                          Evaluate the latest fine-tuned policy"
	@echo "  make zero                          Run the zero agent with visualization"
	@echo "  make tensorboard                   Start TensorBoard"
	@echo ""
	@echo "Examples:"
	@echo "  make train NUM_ENVS=96 ITERATIONS=150"
	@echo "  make train INIT_CHECKPOINT=path/to/dagger/best.pt"
	@echo "  make train DEVICE=GPU NUM_ENVS=256"
	@echo "  make train DEVICE=cuda:1"
	@echo "  make resume ITERATIONS=150"
	@echo "  make resume CHECKPOINT=path/to/model.pt ITERATIONS=150"
	@echo "  make play CHECKPOINT=latest"
	@echo "  make play PLAY_LOOP=1              Replay episodes until the viewer closes"
	@echo "  make play PLAY_VIZ=none PLAY_ENVS=128"
	@echo "  make play CHECKPOINT=logs/dagger/round_02/best.pt PLAY_STD=0.01"
	@echo "  make tensorboard TENSORBOARD_PORT=6007"

train:
	@test -f "$(INIT_CHECKPOINT)" || { echo "ECO65 initialization checkpoint not found: $(INIT_CHECKPOINT). Train ECO65 BC/DAgger first or set INIT_CHECKPOINT explicitly."; exit 1; }
	$(ISAACLAB) train \
		--rl_library rsl_rl \
		--task $(TASK) \
		--num_envs $(NUM_ENVS) \
		--max_iterations $(ITERATIONS) \
		--device $(RUN_DEVICE) \
		--viz $(TRAIN_VIZ) \
		--experiment_name "$(EXPERIMENT_NAME)" \
		--checkpoint "$(INIT_CHECKPOINT)" \
		--no-resume_optimizer_state \
		agent.device=$(RUN_DEVICE)

resume:
	$(ISAACLAB) train \
		--rl_library rsl_rl \
		--task $(TASK) \
		--num_envs $(NUM_ENVS) \
		--max_iterations $(ITERATIONS) \
		--device $(RUN_DEVICE) \
		--viz $(TRAIN_VIZ) \
		--experiment_name "$(EXPERIMENT_NAME)" \
		--checkpoint "$(CHECKPOINT)" \
		--resume_optimizer_state \
		agent.device=$(RUN_DEVICE)

play:
	uv run python scripts/play_bc.py \
		--num_envs $(PLAY_ENVS) \
		--device $(RUN_DEVICE) \
		--viz $(PLAY_VIZ) \
		--checkpoint "$(CHECKPOINT)" \
		--experiment-name "$(EXPERIMENT_NAME)" \
		--seed $(PLAY_SEED) \
		--action-std $(PLAY_STD) \
		--zero-warmup $(if $(filter none,$(PLAY_VIZ)),,--real-time) $(if $(filter 1,$(PLAY_LOOP)),--loop)

zero:
	$(ISAACLAB) zero_agent \
		--task $(TASK) \
		--num_envs 1 \
		--device $(RUN_DEVICE) \
		--viz $(PLAY_VIZ) \
		--max_steps $(CHECK_STEPS)

tensorboard:
	uv run tensorboard \
		--logdir logs/rsl_rl/$(EXPERIMENT_NAME) \
		--port $(TENSORBOARD_PORT)
