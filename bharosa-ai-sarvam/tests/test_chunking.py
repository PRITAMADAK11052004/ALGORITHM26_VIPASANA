import unittest

from bharosa.documents import split_into_chunks


class ChunkingTests(unittest.TestCase):
    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(split_into_chunks("   \n\n  "), [])

    def test_short_text_is_single_chunk(self):
        text = "This is a short document."
        self.assertEqual(split_into_chunks(text, 100, 10), [text])

    def test_long_text_respects_chunk_limit(self):
        text = ("A sentence about retrieval augmented generation. " * 100).strip()
        chunks = split_into_chunks(text, chunk_size=250, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 250 for chunk in chunks))

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            split_into_chunks("abc", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
