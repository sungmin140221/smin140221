#!/usr/bin/env python3
"""Main entry point for Cursor AI Agent"""

import os
import sys
import asyncio
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from src.agent import CursorAIAgent
from src.ui.cli import CLIInterface
from src.ui.server import create_app
from src.data.preprocessing import DataProcessor
from src.model.architecture import TransformerModel
from src.model.training import Trainer


def create_dummy_model(output_path: str = "./model/checkpoints/model.pt") -> None:
    """Create dummy model for demo purposes"""
    import torch

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    model = TransformerModel(
        vocab_size=50000,
        hidden_dim=768,
        num_layers=12,
        num_heads=12,
    )

    checkpoint = {
        "model": model.state_dict(),
        "config": model.config,
    }

    torch.save(checkpoint, output_path)
    print(f"Created dummy model at {output_path}")


async def cli_mode(model_path: str, search_key: str) -> None:
    """Run CLI interface"""
    agent = CursorAIAgent(
        model_path=model_path,
        search_api_key=search_key,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    cli = CLIInterface(agent)
    await cli.run()


def server_mode(model_path: str, search_key: str, host: str, port: int) -> None:
    """Run API server"""
    import uvicorn
    import torch

    agent = CursorAIAgent(
        model_path=model_path,
        search_api_key=search_key,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    app = create_app(agent)
    uvicorn.run(app, host=host, port=port)


def preprocess_mode(dataset: str, output: str, max_samples: int) -> None:
    """Preprocess datasets"""
    processor = DataProcessor(output_dir=output)
    processor.process_dataset(
        dataset_name=dataset,
        max_samples=max_samples,
    )


def train_mode(config_path: str, device: str, num_gpus: int) -> None:
    """Train model"""
    print(f"Training model with {num_gpus} GPU(s)...")
    print("Training pipeline not yet implemented in this demo.")


def main():
    parser = argparse.ArgumentParser(description="Cursor AI Agent")
    subparsers = parser.add_subparsers(dest="mode", help="Operation mode")

    # CLI mode
    cli_parser = subparsers.add_parser("cli", help="Run CLI interface")
    cli_parser.add_argument(
        "--model",
        type=str,
        default="./model/checkpoints/model.pt",
        help="Model path",
    )
    cli_parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("TAVILY_API_KEY"),
        help="Tavily API key",
    )

    # Server mode
    server_parser = subparsers.add_parser("server", help="Run API server")
    server_parser.add_argument(
        "--model",
        type=str,
        default="./model/checkpoints/model.pt",
        help="Model path",
    )
    server_parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("TAVILY_API_KEY"),
        help="Tavily API key",
    )
    server_parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Server host",
    )
    server_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port",
    )

    # Preprocess mode
    preprocess_parser = subparsers.add_parser(
        "preprocess", help="Preprocess datasets"
    )
    preprocess_parser.add_argument(
        "--dataset",
        type=str,
        choices=["wikitext", "openwebtext"],
        default="wikitext",
        help="Dataset name",
    )
    preprocess_parser.add_argument(
        "--output",
        type=str,
        default="./data/processed",
        help="Output directory",
    )
    preprocess_parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples",
    )

    # Train mode
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Config file",
    )
    train_parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda/cpu)",
    )
    train_parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs",
    )

    args = parser.parse_args()

    # Create dummy model if not exists
    if not Path("./model/checkpoints/model.pt").exists():
        create_dummy_model()

    # Route to appropriate mode
    if args.mode == "cli":
        asyncio.run(cli_mode(args.model, args.api_key))
    elif args.mode == "server":
        server_mode(args.model, args.api_key, args.host, args.port)
    elif args.mode == "preprocess":
        preprocess_mode(args.dataset, args.output, args.max_samples)
    elif args.mode == "train":
        train_mode(args.config, args.device, args.num_gpus)
    else:
        print("Please specify a mode: cli, server, preprocess, or train")
        parser.print_help()


if __name__ == "__main__":
    import torch

    main()
