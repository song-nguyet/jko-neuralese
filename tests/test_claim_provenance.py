import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


class TestClaimProvenance(unittest.TestCase):
    def load(self, name):
        return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))

    def test_relay_artifact_records_token_embedding_provenance(self):
        relay = self.load("cross_family_30layer_relay_telemetry.json")
        self.assertIn("token-embedding", relay["experiment"].lower())
        self.assertEqual(
            relay["input_provenance"],
            "qwen25_05b_embed_tokens_rows_not_transformer_hidden_states",
        )
        for mode in relay["unseen_12_tasks_evaluation"].values():
            for task in mode["tasks"]:
                self.assertIn("qwen_embedding_subject", task)
                self.assertNotIn("qwen_hidden_subject", task)

    def test_adapter_artifact_discloses_baseline_and_scope(self):
        adapter = self.load("trained_30layer_adapter_metrics.json")
        self.assertIn("benchmark_scope", adapter)
        self.assertIn("baseline_summary", adapter)
        self.assertIn("direct_0hop", adapter["baseline_summary"])
        self.assertIn("smollm2_token_embeddings", adapter["input_provenance"])

    def test_bridge_and_3llm_artifacts_disclose_embedding_scope(self):
        bridge = self.load("learned_bridge_v3_metrics.json")
        pentalogy = self.load("pentalogy_3llm_empirical.json")
        self.assertIn("token_embedding_rows", bridge["input_provenance"])
        self.assertIn("token_embedding_rows", pentalogy["input_provenance"])
        self.assertIn("not end-to-end", bridge["evaluation_scope"].lower())
        self.assertIn("not end-to-end", pentalogy["scope"].lower())

    def test_full_benchmark_labels_jko_ensemble_as_heuristic(self):
        full = self.load("full_30layer_smollm2_benchmark.json")
        self.assertIn("heuristic", full["jko_wasserstein_method"])
        self.assertIn("not_a_trained_jko_policy", full["jko_wasserstein_method"])

    def test_readme_does_not_claim_qwen_hidden_state_relay(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("hidden-state vectors", readme)
        self.assertIn("token-embedding rows", readme)


if __name__ == "__main__":
    unittest.main()
