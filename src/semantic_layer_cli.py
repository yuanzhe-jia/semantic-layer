"""Command-line interface for semantic-layer generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_layer_generator import PipelineConfig, SemanticLayerPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate business semantic layer JSON.")
    parser.add_argument(
        "-c",
        "--config",
        default="config/example.json",
        help="Path to a JSON pipeline config file.",
    )
    parser.add_argument(
        "--tracking-logs",
        help="Optional local tracking logs JSON path. Overrides config.tracking_logs_path.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON path. Defaults to config.output_path or <client_name>_semantic_layer.json.",
    )
    parser.add_argument(
        "--print-summary",
        action="store_true",
        help="Print the generated business node names after writing the output file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig.from_json_file(args.config)
    pipeline = SemanticLayerPipeline(config)
    result = pipeline.run(tracking_logs_path=args.tracking_logs, output_path=args.output)

    if args.print_summary:
        summary = {
            "business_node_count": len(result),
            "business_nodes": sorted(
                [v["node_name"] for v in result.values()]
            ),
        }
        print(json.dumps(summary, indent=2))
    else:
        target = Path(
            args.output or config.output_path or f"{config.client_name}_semantic_layer.json"
        )
        print(f"Saved to: {target}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
