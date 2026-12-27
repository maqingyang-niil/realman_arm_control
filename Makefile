.DEFAULT_GOAL := help

TASK ?= RealmanArmControl-Reach-RM65
DEVICE ?= cpu
NUM_ENVS ?= 96
ITERATIONS ?= 5000
TRAIN_VIZ ?= none
PLAY_ENVS ?= 1
PLAY_VIZ ?= newton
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
	@echo "  make train                         Train the policy"
	@echo "  make resume                        Continue training from the latest checkpoint"
	@echo "  make play                          Play the latest checkpoint"
	@echo "  make zero                          Run the zero agent with visualization"
	@echo "  make tensorboard                   Start TensorBoard"
	@echo ""
	@echo "Examples:"
	@echo "  make train NUM_ENVS=32 ITERATIONS=2000"
	@echo "  make train DEVICE=GPU NUM_ENVS=256"
	@echo "  make train DEVICE=cuda:1"
	@echo "  make resume ITERATIONS=2000"
	@echo "  make resume CHECKPOINT=path/to/model.pt ITERATIONS=2000"
	@echo "  make play CHECKPOINT=latest"
	@echo "  make tensorboard TENSORBOARD_PORT=6007"

train:
	$(ISAACLAB) train \
		--rl_library rsl_rl \
		--task $(TASK) \
		--num_envs $(NUM_ENVS) \
		--max_iterations $(ITERATIONS) \
		--device $(RUN_DEVICE) \
		--viz $(TRAIN_VIZ) \
		agent.device=$(RUN_DEVICE)

resume:
	$(ISAACLAB) train \
		--rl_library rsl_rl \
		--task $(TASK) \
		--num_envs $(NUM_ENVS) \
		--max_iterations $(ITERATIONS) \
		--device $(RUN_DEVICE) \
		--viz $(TRAIN_VIZ) \
		--checkpoint "$(CHECKPOINT)" \
		--resume_optimizer_state \
		agent.device=$(RUN_DEVICE)

play:
	$(ISAACLAB) play \
		--rl_library rsl_rl \
		--task $(TASK) \
		--num_envs $(PLAY_ENVS) \
		--device $(RUN_DEVICE) \
		--viz $(PLAY_VIZ) \
		--checkpoint $(CHECKPOINT) \
		--real-time \
		agent.device=$(RUN_DEVICE)

zero:
	$(ISAACLAB) zero_agent \
		--task $(TASK) \
		--num_envs 1 \
		--device $(RUN_DEVICE) \
		--viz $(PLAY_VIZ) \
		--max_steps $(CHECK_STEPS)

tensorboard:
	uv run tensorboard \
		--logdir logs/rsl_rl/rm65_reach \
		--port $(TENSORBOARD_PORT)
