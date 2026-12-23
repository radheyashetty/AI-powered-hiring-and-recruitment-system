from pathlib import Path
from typing import List, Union
import pymupdf


class PDFReader:
    def __init__(self, file: Union[str, Path]):
        self.file = Path(file)

    def extract_links(self) -> List[str]:
        """Extract all hyperlink URIs embedded in the PDF pages."""
        extracted_links = []
        with pymupdf.open(self.file) as pdf:
            for page in pdf:
                for link in page.get_links():
                    uri = link.get("uri")
                    if uri and str(uri).strip():
                        clean_uri = str(uri).strip()
                        if clean_uri not in extracted_links:
                            extracted_links.append(clean_uri)
        return extracted_links

    def read(self) -> str:
        """Extract text from the PDF, appending any embedded hyperlink annotations."""
        text_pages = []
        extracted_links = []

        with pymupdf.open(self.file) as pdf:
            for page in pdf:
                text_pages.append(page.get_text())
                for link in page.get_links():
                    uri = link.get("uri")
                    if uri and str(uri).strip():
                        clean_uri = str(uri).strip()
                        if clean_uri not in extracted_links:
                            extracted_links.append(clean_uri)

        full_text = "\n".join(text_pages)

        # Append hyperlinks that are not already present in the plain text
        if extracted_links:
            unlisted_links = [link for link in extracted_links if link not in full_text]
            if unlisted_links:
                full_text += "\n\nLINKS:\n" + "\n".join(unlisted_links)

        return full_text
