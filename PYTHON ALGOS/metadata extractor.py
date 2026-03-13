import argparse
import json
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parents[1]


def find_existing_path(*candidates):
	for candidate in candidates:
		path = BASE / candidate
		if path.exists():
			return path
	return BASE / candidates[0]


COUGH_DIR = find_existing_path(
	Path("TEST") / "public_dataset" / "public_dataset",
	Path("public_dataset") / "public_dataset",
)
DEFAULT_OUTPUT = BASE / "outputs" / "cough_metadata.csv"


def extract_record(json_path):
	with json_path.open("r", encoding="utf-8") as handle:
		payload = json.load(handle)

	record = {
		"file_stem": json_path.stem,
		"json_path": str(json_path),
		"webm_path": str(json_path.with_suffix(".webm")),
		"webm_exists": json_path.with_suffix(".webm").exists(),
	}

	if isinstance(payload, dict):
		for key, value in payload.items():
			if isinstance(value, (str, int, float, bool)) or value is None:
				record[key] = value
			else:
				record[key] = json.dumps(value, ensure_ascii=True)

	return record


def build_metadata_table(source_dir):
	rows = []
	for index, json_path in enumerate(sorted(source_dir.glob("*.json"))):
		if index % 1000 == 0:
			print(f"Processed {index} metadata files")
		try:
			rows.append(extract_record(json_path))
		except Exception as error:
			rows.append({
				"file_stem": json_path.stem,
				"json_path": str(json_path),
				"error": str(error),
			})
	return pd.DataFrame(rows)


def parse_args():
	parser = argparse.ArgumentParser(description="Extract cough JSON metadata into a CSV file.")
	parser.add_argument("--source-dir", type=Path, default=COUGH_DIR)
	parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	args.output.parent.mkdir(parents=True, exist_ok=True)
	df = build_metadata_table(args.source_dir)
	df.to_csv(args.output, index=False)
	print(f"Saved {len(df)} rows to {args.output}")
