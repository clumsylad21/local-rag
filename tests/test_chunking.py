import hashlib
import unittest
from src.ingestion import Document
from src.chunking import ChunkConfig, chunk_document, chunk_documents


def doc(text, path='a.md'):
    raw = text.encode('utf-8')
    return Document(hashlib.sha256(path.encode()).hexdigest(), path, text,
                    hashlib.sha256(raw).hexdigest(), len(raw))


class TestChunking(unittest.TestCase):
    def assert_coverage(self, d, chunks, cap):
        covered = set()
        for c in chunks:
            self.assertEqual(c.text, d.text[c.char_start:c.char_end])
            self.assertLessEqual(len(c.text), cap)
            self.assertTrue(c.text.strip())
            covered.update(range(c.char_start, c.char_end))
            self.assertEqual(c.line_start, d.text.count('\n', 0, c.char_start)+1)
            self.assertEqual(c.line_end, d.text.count('\n', 0, c.char_end-1)+1)
        self.assertTrue(all(i in covered or ch.isspace() for i,ch in enumerate(d.text)))

    def test_short_text_and_unicode(self):
        d = doc('é — abc\r\nmore', 'a.txt')
        chunks = chunk_document(d)
        self.assertEqual(len(chunks), 1)
        self.assert_coverage(d, chunks, 700)

    def test_heading_hierarchy(self):
        d = doc('# Title\n\n## One\n\nfirst\n\n## Two\n\nsecond\n')
        chunks = chunk_document(d)
        self.assertEqual([c.headings for c in chunks], [('Title','One'),('Title','Two')])
        self.assertNotIn('second', chunks[0].text)
        self.assert_coverage(d, chunks, 700)

    def test_fenced_heading(self):
        d = doc('# Real\n\n```python\n# not a heading\n```\n')
        self.assertEqual(chunk_document(d)[0].headings, ('Real',))

    def test_plain_text_no_heading(self):
        self.assertEqual(chunk_document(doc('# text\nbody','a.txt'))[0].headings, ())

    def test_paragraph_boundary(self):
        d = doc('a '*24+'\n\n'+'b '*24, 'a.txt')
        c = chunk_document(d, ChunkConfig(64, 12))
        self.assertEqual(len(c), 2)
        self.assertEqual(c[0].char_end, c[1].char_start)
        self.assert_coverage(d,c,64)

    def test_long_paragraph_overlap(self):
        d = doc('alpha beta gamma '*100,'a.txt')
        c = chunk_document(d,ChunkConfig(100,20))
        self.assertGreater(c[0].char_end,c[1].char_start)
        self.assert_coverage(d,c,100)

    def test_unbroken_long_text(self):
        d = doc('x'*1000,'a.txt')
        self.assert_coverage(d,chunk_document(d,ChunkConfig(64,12)),64)

    def test_no_overlap(self):
        d = doc('alpha '*100,'a.txt')
        c = chunk_document(d,ChunkConfig(64,0))
        self.assertTrue(all(a.char_end == b.char_start for a,b in zip(c,c[1:])))
        self.assert_coverage(d,c,64)

    def test_ids_deterministic_and_content_sensitive(self):
        d = doc('hello world')
        self.assertEqual(chunk_document(d),chunk_document(d))
        self.assertNotEqual(chunk_document(d)[0].chunk_id,chunk_document(doc('hello earth'))[0].chunk_id)
        self.assertNotEqual(chunk_document(d)[0].chunk_id,chunk_document(doc('hello world','b.md'))[0].chunk_id)

    def test_document_order(self):
        self.assertEqual([c.source_path for c in chunk_documents([doc('b','b.md'),doc('a')])],['a.md','b.md'])

    def test_config_validation(self):
        for args in [(0,0),(64,32),(64,-1),(True,0),(64,1.5)]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                ChunkConfig(*args)

    def test_whitespace_and_heading_only(self):
        for text in ('\n  \n','# Title\n\n','\n'*100+'hello'+'\n'*100):
            d = doc(text)
            self.assert_coverage(d,chunk_document(d,ChunkConfig(64,12)),64)
