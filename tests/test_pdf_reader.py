import io
import unittest
from pathlib import Path
import pymupdf
from src.parser.pdf_reader import PDFReader


class PDFReaderTests(unittest.TestCase):

    def test_extract_hyperlinks_from_pdf(self):
        # Create an in-memory PDF with text and embedded hyperlink annotations
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Radheya Shetty radheyashetty")
        page.insert_link({
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(50, 50, 100, 60),
            "uri": "https://github.com/radheyashetty"
        })
        page.insert_link({
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(110, 50, 160, 60),
            "uri": "https://www.linkedin.com/in/radheyashetty/"
        })

        test_pdf_path = Path("test_hyperlinks.pdf")
        doc.save(test_pdf_path)
        doc.close()

        try:
            reader = PDFReader(test_pdf_path)
            links = reader.extract_links()
            self.assertIn("https://github.com/radheyashetty", links)
            self.assertIn("https://www.linkedin.com/in/radheyashetty/", links)

            full_text = reader.read()
            self.assertIn("LINKS:", full_text)
            self.assertIn("https://github.com/radheyashetty", full_text)
            self.assertIn("https://www.linkedin.com/in/radheyashetty/", full_text)

        finally:
            if test_pdf_path.exists():
                test_pdf_path.unlink()


if __name__ == "__main__":
    unittest.main()
