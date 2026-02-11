#!/usr/bin/env python
"""
Simple OpenAI Vision client.

Usage examples:

  # Analyze an image from a URL
  python vision_client.py --url "https://example.com/image.jpg" \
      --prompt "What is in this image?"

  # Analyze a local image file
  python vision_client.py --file "/path/to/image.jpg" \
      --prompt "Describe this image in detail."

Requirements:
  pip install openai
Environment:
  # Either export your key:
  #   export OPENAI_API_KEY="sk-..."
  # Or put it in a local .env file next to this script:
  #   OPENAI_API_KEY=sk-...
"""

import argparse
import base64
import os
from typing import Optional

from openai import OpenAI


def _load_api_key_from_env_file() -> None:
    """
    Ensure OPENAI_API_KEY is set, loading from a local .env file if needed.

    This avoids importing extra dependencies; it just looks for a line like:
      OPENAI_API_KEY=sk-...
    in a .env file in the same directory as this script.
    """
    if "OPENAI_API_KEY" in os.environ and os.environ["OPENAI_API_KEY"]:
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(script_dir, ".env")
    if not os.path.isfile(env_path):
        return

    try:
        with open(env_path, encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if not line.startswith("OPENAI_API_KEY="):
                    continue
                _, value = line.split("=", 1)
                value = value.strip().strip('"').strip("'")
                if value:
                    os.environ["OPENAI_API_KEY"] = value
                break
    except OSError:
        # Silently ignore .env read issues; OpenAI client will error if key is missing.
        return


_load_api_key_from_env_file()

# Create a single shared client (uses OPENAI_API_KEY from env or .env)
client = OpenAI()

DEFAULT_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4.1-mini")

# Default prompt specialized for Old Uyghur manuscript study
DEFAULT_OLD_UYGHUR_PROMPT = (
    "You are an expert in Old Uyghur manuscripts and historical Turkic linguistics. "
    "For this image, do the following as clearly as possible:\n"
    "1) Describe the script and layout (lines, columns, margins, decorations).\n"
    "2) Identify the language and script (e.g. Old Uyghur, Chaghatay, Arabic, etc.) "
    "and explain the main paleographic features you see.\n"
    "3) If possible, transcribe any legible text using a Latin transliteration system, "
    "indicating line breaks.\n"
    "4) Give a brief summary of the likely content or genre (e.g. religious, legal, literary).\n"
    "5) Point out details that would help a learner start to read and understand similar manuscripts."
)


def analyze_image_url(image_url: str, prompt: str, model: Optional[str] = None) -> str:
    """
    Analyze an image available at a public URL using the Responses API.
    """
    model = model or DEFAULT_MODEL

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": image_url,
                    },
                ],
            }
        ],
    )

    # responses.create returns output_text convenience property
    return response.output_text


def _encode_image_to_data_url(path: str) -> str:
    """
    Encode a local image file to a base64 data URL.
    """
    # Infer mime type from extension (basic; adjust if needed)
    ext = os.path.splitext(path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        mime = "image/jpeg"
    elif ext == ".png":
        mime = "image/png"
    elif ext == ".webp":
        mime = "image/webp"
    elif ext == ".gif":
        mime = "image/gif"
    else:
        # Default to JPEG if unknown
        mime = "image/jpeg"

    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{b64}"


def analyze_image_file(path: str, prompt: str, model: Optional[str] = None) -> str:
    """
    Analyze a local image file using the Responses API by sending it as a base64 data URL.
    """
    model = model or DEFAULT_MODEL
    data_url = _encode_image_to_data_url(path)

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": data_url,
                    },
                ],
            }
        ],
    )

    return response.output_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze images with the OpenAI Vision (Images & Vision) API.\n\n"
            "By default, it uses a prompt tailored to studying Old Uyghur manuscripts."
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--url",
        type=str,
        help="Public URL of the image to analyze.",
    )
    group.add_argument(
        "--file",
        type=str,
        help="Path to a local image file to analyze.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=False,
        default=DEFAULT_OLD_UYGHUR_PROMPT,
        help=(
            "Question or instruction for the model. If omitted, uses a default prompt "
            "optimized for analyzing Old Uyghur manuscripts."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model name to use (default: {DEFAULT_MODEL}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.url:
        result = analyze_image_url(args.url, args.prompt, args.model)
    else:
        if not os.path.isfile(args.file):
            raise FileNotFoundError(f"Image file not found: {args.file}")
        result = analyze_image_file(args.file, args.prompt, args.model)

    print(result)


if __name__ == "__main__":
    main()

