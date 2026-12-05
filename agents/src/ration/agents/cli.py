"""``python -m ration.agents.cli --product poultry --as-of 2026-12-07``"""

from __future__ import annotations

import argparse
import json
from datetime import date

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    from ..llm import MistralLLM
    from .pipeline import run_pipeline
    from .shared.data import PRODUCTS

    ap = argparse.ArgumentParser(description="Run the RATION agents for one product and date.")
    ap.add_argument("--product", default="poultry", choices=sorted(PRODUCTS))
    ap.add_argument("--as-of", default=date.today().isoformat(), help="decision date (YYYY-MM-DD)")
    ap.add_argument("--model", default=None, help="Mistral model id (default: MISTRAL_MODEL env)")
    args = ap.parse_args()

    result = run_pipeline(
        args.product, date.fromisoformat(args.as_of), MistralLLM(model=args.model)
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
