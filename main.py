import argparse
import pprint
from pathlib import Path

from src.parser.pdf_reader import PDFReader
from src.parser.cleaner import TextCleaner
from src.parser.resume_parser import ResumeParser


def parse_args():
	default_pdf = Path(__file__).parent / "data" / "raw_resumes" / "C001.pdf"
	argument_parser = argparse.ArgumentParser(description="Parse a resume PDF into candidate data.")
	argument_parser.add_argument("pdf", nargs="?", type=Path, default=default_pdf)
	argument_parser.add_argument("--github-url", help="Optional GitHub profile URL to enrich the candidate.")
	argument_parser.add_argument("--job-description", help="Optional job description for GitHub compatibility.")
	return argument_parser.parse_args()


def main():
	args = parse_args()
	reader = PDFReader(args.pdf)
	cleaner = TextCleaner()
	parser = ResumeParser()

	text = reader.read()
	clean_text = cleaner.clean(text)
	candidate = parser.parse(
		clean_text,
		github_url=args.github_url,
		job_description=args.job_description,
	)
	pprint.pprint(candidate)


if __name__ == "__main__":
	main()
