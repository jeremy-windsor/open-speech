.PHONY: cpu-build cpu-up cpu-health cpu-down docker-gpu-build docker-gpu-push

IMAGE ?= jwindsor1/open-speech
TAG ?= dev
GPU_TAG ?= $(IMAGE):cuda-$(TAG)
CPU_TAG ?= $(IMAGE):cpu

# CPU image with Compose. Avoids the CUDA image build path.
cpu-build:
	docker compose -f docker-compose.cpu.yml build

cpu-up:
	docker compose -f docker-compose.cpu.yml up -d

cpu-health:
	curl -fsSk https://localhost:8100/health

cpu-down:
	docker compose -f docker-compose.cpu.yml down

# Intended for a machine with Docker and enough disk for the CUDA image.
docker-gpu-build:
	docker build -f Dockerfile -t $(GPU_TAG) -t $(IMAGE):latest .

docker-gpu-push:
	docker push $(GPU_TAG)
	docker push $(IMAGE):latest
