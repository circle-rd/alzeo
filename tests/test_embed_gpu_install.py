#!/usr/bin/env python3
"""The GPU engine for the embeddings lane: TEI's candle backend on CUDA.

Upstream v1.60.0 serves this lane with TEI on the CPU. This branch replaces its unit with the
ARM64 CUDA build of the same TEI release, on the same model, dtype, pooling and port. These tests
pin the engine, the model, the proof that caught the llama.cpp nulls, and the rollback that keeps
a failed GPU start from leaving the box without embeddings.
"""
import pathlib
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = (REPO / "embed-gpu-install.sh").read_text()
UNIT = (REPO / "embed-gpu.service.template").read_text()
DOCS = (REPO / "docs/embedding-gpu.md").read_text()


class TheEngine(unittest.TestCase):
    def test_the_arm64_cuda_image_is_pinned(self):
        self.assertIn("ghcr.io/huggingface/text-embeddings-inference@sha256:"
                      "a8f7f1b33b18a8a8d87b9f16268803ce83c9b4dd33fc05424b3b5375bf18c85c", INSTALLER)
        self.assertIn("docker pull --platform linux/arm64", INSTALLER)

    def test_it_is_the_same_model_dtype_pooling_and_port(self):
        self.assertIn('EMBED_MODEL="${EMBED_MODEL:-perplexity-ai/pplx-embed-v1-0.6b}"', INSTALLER)
        self.assertIn('EMBED_REV="${EMBED_REV:-2c4d510dd4a732063c31a0f70193e35067b51fd8}"', INSTALLER)
        self.assertIn("UNIT=qwen38-embed.service", INSTALLER)
        self.assertIn('PORT="${EMBED_PORT:-30028}"', INSTALLER)
        self.assertIn("--dtype float32 --pooling mean", UNIT)
        self.assertIn("--served-model-name __EMBED_NAME__", UNIT)
        self.assertIn("--max-batch-tokens __EMBED_MAX_BATCH_TOKENS__", UNIT)

    def test_it_runs_on_the_gpu_with_no_key_and_on_loopback(self):
        self.assertIn("--gpus all --network host --shm-size 1g", UNIT)
        self.assertIn("--hostname 127.0.0.1 --port __EMBED_PORT__", UNIT)
        self.assertNotIn("--api-key", UNIT)
        self.assertNotIn("--api-key-file", INSTALLER)
        self.assertNotIn("EMBED_API_KEY", INSTALLER)
        self.assertFalse([ln for ln in UNIT.splitlines() if ln.startswith("Conflicts=")])

    def test_it_reuses_the_upstream_model_cache_and_pins(self):
        self.assertIn("install-embeddings.sh\" --fetch", INSTALLER)
        self.assertIn("HF_CACHE", INSTALLER)
        self.assertIn("1_Pooling/config.json", INSTALLER)
        self.assertIn("model.safetensors", INSTALLER)
        # the host path is checked before the start; the container path is what TEI opens
        self.assertIn('csnap="__EMBED_CONTAINER_SNAP__"', UNIT)
        self.assertIn('--model-id "$csnap"', UNIT)
        self.assertIn("/root/.cache/huggingface/hub/", INSTALLER)
        # the candle backend does not read the ONNX export
        self.assertNotIn("onnx/model.onnx", INSTALLER)

    def test_the_unit_refuses_a_missing_model_or_room_without_a_retry_loop(self):
        self.assertIn("RestartPreventExitStatus=78", UNIT)
        self.assertIn("lacks its model", UNIT)
        self.assertIn("lacks room", UNIT)


class TheProof(unittest.TestCase):
    def test_the_short_proof_checks_finiteness_and_norm(self):
        self.assertIn("math.isfinite", INSTALLER)
        self.assertIn("abs(norm(r[\"embedding\"]) - 1.0) < 0.01", INSTALLER)

    def test_the_realistic_proof_refuses_null_vectors(self):
        self.assertIn("eight ~750-token chunks", DOCS)
        self.assertIn("null vectors in rows", INSTALLER)
        self.assertIn("does not hold for realistic chunks", INSTALLER)

    def test_it_compares_to_the_tei_lane_it_replaces(self):
        self.assertIn("cosine against the lane in place", INSTALLER)
        self.assertIn("cos > 0.999", INSTALLER)
        self.assertIn("reference vector", INSTALLER)

    def test_a_failed_proof_restores_the_previous_tei_unit(self):
        self.assertIn("rollback()", INSTALLER)
        self.assertIn("previous TEI unit was restored", INSTALLER)
        self.assertIn("qwen38-embed.service.pre-gpu", INSTALLER)

    def test_the_proxy_is_asked_with_the_boxs_key_and_a_404_is_named(self):
        self.assertIn("/v1/embeddings", INSTALLER)
        self.assertIn("Authorization: Bearer $KEY", INSTALLER)
        self.assertIn("the deployed proxy predates the embeddings route", INSTALLER)


class TheCleanup(unittest.TestCase):
    def test_it_clears_the_first_gpu_deployments_leftovers(self):
        # the llama.cpp deployment pinned EMBED_UPSTREAM at 30026 in a drop-in, and left a launcher
        self.assertIn("qwen38-keepalive.service.d", INSTALLER)
        self.assertIn("embed.conf", INSTALLER)
        self.assertIn("launch-embed.sh", INSTALLER)
        self.assertIn("systemctl restart qwen38-keepalive.service", INSTALLER)


class TheDocs(unittest.TestCase):
    def test_the_gpu_engine_and_its_measure_are_named(self):
        self.assertIn("candle on CUDA", DOCS)
        self.assertIn("9,157 tokens/s", DOCS)
        self.assertIn("0.99999", DOCS)
        self.assertIn("2,683 MiB", DOCS)

    def test_the_llamacpp_path_is_documented_as_rejected(self):
        self.assertIn("null vectors", DOCS)
        self.assertIn("39 of 40", DOCS)
        self.assertIn("llama.cpp#20055", DOCS)
        self.assertIn("./install-embeddings.sh", DOCS)


if __name__ == "__main__":
    unittest.main()
