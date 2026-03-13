import argparse
from pathlib import Path
import shutil
import subprocess

def convert_webm_to_wav(input_file, output_file, sample_rate=22050):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise FileNotFoundError("ffmpeg executable not found on PATH")

    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(input_file),
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(output_file),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def convert_directory(source_dir, output_dir, limit=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(source_dir.glob("*.webm"))
    if limit is not None:
        files = files[:limit]

    converted = 0
    for index, input_file in enumerate(files):
        output_file = output_dir / f"{input_file.stem}.wav"
        try:
            convert_webm_to_wav(input_file, output_file)
            converted += 1
        except Exception as error:
            print(f"Failed: {input_file.name} -> {error}")
        if index % 250 == 0:
            print(f"Processed {index}/{len(files)} files")

    print(f"Converted {converted} files to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert one WebM file or a whole folder to WAV.")
    parser.add_argument("--input", type=Path, help="Single input .webm file")
    parser.add_argument("--output", type=Path, help="Single output .wav file")
    parser.add_argument("--source-dir", type=Path, help="Directory containing .webm files")
    parser.add_argument("--output-dir", type=Path, help="Directory for converted .wav files")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.input and args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        convert_webm_to_wav(args.input, args.output)
        print(f"Converted {args.input} -> {args.output}")
    elif args.source_dir and args.output_dir:
        convert_directory(args.source_dir, args.output_dir, limit=args.limit)
    else:
        raise ValueError("Provide either --input/--output or --source-dir/--output-dir")