import sys
import types
import unittest
from unittest.mock import patch

import rag

try:
    import rag_local_ai
except ModuleNotFoundError as exc:
    if exc.name != "llama_cpp":
        raise
    llama_cpp = types.ModuleType("llama_cpp")
    llama_cpp.Llama = object
    with patch.dict(sys.modules, {"llama_cpp": llama_cpp}):
        import rag_local_ai


class NoPdfsStartupTests(unittest.TestCase):
    def test_cloud_mode_skips_clients_and_models_without_pdfs(self):
        with (
            patch("rag.find_pdfs", return_value=[]),
            patch("rag.get_qdrant") as get_qdrant,
            patch("rag.load_embedder") as load_embedder,
            patch("rag.get_gemini") as get_gemini,
        ):
            self.assertEqual(rag.main(), 1)

        get_qdrant.assert_not_called()
        load_embedder.assert_not_called()
        get_gemini.assert_not_called()

    def test_offline_mode_skips_clients_and_models_without_pdfs(self):
        with (
            patch("rag_local_ai.rag_core.find_pdfs", return_value=[]),
            patch("rag_local_ai.rag_core.get_qdrant") as get_qdrant,
            patch("rag_local_ai.rag_core.load_embedder") as load_embedder,
            patch("rag_local_ai.load_gemma") as load_gemma,
        ):
            self.assertEqual(rag_local_ai.main(), 1)

        get_qdrant.assert_not_called()
        load_embedder.assert_not_called()
        load_gemma.assert_not_called()


if __name__ == "__main__":
    unittest.main()
