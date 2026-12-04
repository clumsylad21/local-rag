import hashlib
from pathlib import Path
import tempfile
import unittest

from src.ingestion import load_documents


class TestIngestion(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def put(self, name, raw):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return path

    def test_recursive_order_and_extensions(self):
        self.put('z.TXT', b'z')
        self.put('nested/b.MD', b'b')
        self.put('a.md', b'a')
        self.put('other.pdf', b'ignored')
        r = load_documents(self.root)
        self.assertEqual([d.source_path for d in r.documents], ['a.md', 'nested/b.MD', 'z.TXT'])
        self.assertEqual(r.ignored_unsupported, 1)
        self.assertFalse(r.issues)
        self.assertEqual(r, load_documents(self.root))

    def test_exact_unicode_and_offsets(self):
        raw = '\ufeff# Title\r\n\r\nGPU — café\n  '.encode('utf-8')
        self.put('test.md', raw)
        doc = load_documents(self.root).documents[0]
        self.assertEqual(doc.text.encode('utf-8'), raw)
        self.assertEqual(doc.text[doc.text.index('GPU'):doc.text.index('GPU')+10], 'GPU — café')
        self.assertEqual(doc.size_bytes, len(raw))
        self.assertEqual(doc.content_hash, hashlib.sha256(raw).hexdigest())

    def test_duplicates_keep_provenance(self):
        self.put('z.md', b'same')
        self.put('a.txt', b'same')
        a, z = load_documents(self.root).documents
        self.assertIsNone(a.duplicate_of)
        self.assertEqual(z.duplicate_of, a.document_id)
        self.assertNotEqual(a.document_id, z.document_id)
        self.assertEqual(a.content_hash, z.content_hash)

    def test_content_update_keeps_identity(self):
        self.put('a.txt', b'old')
        before = load_documents(self.root).documents[0]
        self.put('a.txt', b'new')
        after = load_documents(self.root).documents[0]
        self.assertEqual(before.document_id, after.document_id)
        self.assertNotEqual(before.content_hash, after.content_hash)

    def test_identity_independent_of_root(self):
        self.put('a.txt', b'one')
        with tempfile.TemporaryDirectory() as other:
            (Path(other) / 'a.txt').write_bytes(b'one')
            self.assertEqual(load_documents(self.root), load_documents(other))

    def test_empty_files(self):
        self.put('empty.txt', b'')
        self.put('spaces.md', '\ufeff \n\t'.encode('utf-8'))
        r = load_documents(self.root)
        self.assertFalse(r.documents)
        self.assertEqual([i.reason for i in r.issues], ['empty_document'] * 2)

    def test_bad_encoding_and_nul(self):
        self.put('bad.txt', b'\xff')
        self.put('nul.txt', b'a\x00b')
        self.put('good.txt', b'valid')
        r = load_documents(self.root)
        self.assertEqual([d.source_path for d in r.documents], ['good.txt'])
        self.assertEqual([i.reason for i in r.issues], ['invalid_utf8', 'nul_character'])

    def test_size_limit(self):
        self.put('ok.md', b'1234')
        self.put('large.md', b'12345')
        r = load_documents(self.root, max_file_bytes=4)
        self.assertEqual([d.source_path for d in r.documents], ['ok.md'])
        self.assertEqual(r.issues[0].reason, 'file_too_large')

    def test_invalid_limit(self):
        for n in (0, -1, True, 1.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                load_documents(self.root, max_file_bytes=n)

    def test_invalid_root(self):
        with self.assertRaises(FileNotFoundError):
            load_documents(self.root / 'missing')
        with self.assertRaises(ValueError):
            load_documents(self.put('a.txt', b'x'))

    def test_only_explicit_root(self):
        kb = self.root / 'kb'
        self.put('kb/doc.md', b'allowed')
        self.put('evaluation/answers.md', b'not allowed')
        self.assertEqual([d.source_path for d in load_documents(kb).documents], ['doc.md'])

    def test_links_not_followed(self):
        with tempfile.TemporaryDirectory() as external:
            outside = Path(external)
            (outside / 'secret.txt').write_text('outside', encoding='utf-8')
            try:
                (self.root / 'link.txt').symlink_to(outside / 'secret.txt')
                (self.root / 'linkdir').symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('Symlink creation not permitted on this platform')
            r = load_documents(self.root)
            self.assertFalse(r.documents)
            self.assertEqual([i.reason for i in r.issues], ['linked_entry', 'linked_entry'])
            with self.assertRaises(ValueError):
                load_documents(self.root / 'linkdir')


if __name__ == '__main__':
    unittest.main()
