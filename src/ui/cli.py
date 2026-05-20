"""CLI Interface - Cursor AI Style"""

import asyncio
from typing import Optional
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich import box
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from pathlib import Path

from ..agent import CursorAIAgent, AgentMode, AgentResponse


class CLIInterface:
    """CLI Interface for Cursor AI Agent"""

    def __init__(self, agent: CursorAIAgent):
        self.agent = agent
        self.console = Console()
        self.history_file = Path("./data/.cli_history")
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        self.session = PromptSession(history=FileHistory(str(self.history_file)))
        self.running = False

    async def run(self) -> None:
        """Start CLI interface"""
        self.running = True
        self._print_welcome()

        while self.running:
            try:
                user_input = await self.session.prompt_async("\n[cyan]You:[/cyan] ")
                user_input = user_input.strip()

                if not user_input:
                    continue

                # Handle commands
                if user_input.startswith("/"):
                    await self._handle_command(user_input)
                else:
                    await self._handle_message(user_input)

            except KeyboardInterrupt:
                self._print_goodbye()
                self.running = False
            except Exception as e:
                self.console.print(f"[red]Error: {e}[/red]")

    async def _handle_message(self, user_input: str) -> None:
        """Handle user message"""
        use_search = self.agent.mode == AgentMode.SEARCH or self.agent.mode == AgentMode.RESEARCH

        with self.console.status("[cyan]Thinking...[/cyan]"):
            response = await self.agent.process_message(user_input, use_search=use_search)

        self._print_response(response)

    async def _handle_command(self, command: str) -> None:
        """Handle CLI commands"""
        parts = command.split()
        cmd = parts[0].lower()

        if cmd == "/help":
            self._print_help()
        elif cmd == "/mode":
            if len(parts) > 1:
                mode_name = parts[1].upper()
                try:
                    mode = AgentMode[mode_name]
                    self.agent.set_mode(mode)
                    self.console.print(f"[green]Mode changed to: {mode.value}[/green]")
                except KeyError:
                    self.console.print("[red]Invalid mode[/red]")
            else:
                self.console.print(f"[cyan]Current mode: {self.agent.mode.value}[/cyan]")
        elif cmd == "/clear":
            self.agent.clear_memory()
            self.console.print("[green]Memory cleared[/green]")
        elif cmd == "/stats":
            self._print_stats()
        elif cmd == "/save":
            filepath = parts[1] if len(parts) > 1 else "./data/conversation.json"
            self.agent.save_conversation(filepath)
            self.console.print(f"[green]Conversation saved to {filepath}[/green]")
        elif cmd == "/exit":
            self._print_goodbye()
            self.running = False
        else:
            self.console.print("[red]Unknown command[/red]")

    def _print_response(self, response: AgentResponse) -> None:
        """Print formatted response"""
        # Main response
        self.console.print(f"\n[green]Assistant:[/green]\n{response.content}")

        # Metadata
        meta_items = []
        meta_items.append(f"Mode: [cyan]{response.mode}[/cyan]")
        meta_items.append(f"Time: [cyan]{response.processing_time:.2f}s[/cyan]")
        meta_items.append(f"Confidence: [cyan]{response.confidence:.0%}[/cyan]")

        if response.sources:
            self.console.print("\n[yellow]Sources:[/yellow]")
            for source in response.sources:
                self.console.print(f"  • {source}")

        self.console.print(f"\n{' • '.join(meta_items)}")

    def _print_stats(self) -> None:
        """Print agent statistics"""
        stats = self.agent.get_stats()
        table = Table(title="Agent Statistics", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")

        for key, value in stats.items():
            if key != "created_at":
                table.add_row(key, str(value))

        self.console.print(table)

    def _print_help(self) -> None:
        """Print help information"""
        help_text = """
# Cursor AI Agent - Commands

- `/mode [CHAT|SEARCH|CODE|ANALYSIS|RESEARCH]` - Change agent mode
- `/clear` - Clear conversation memory
- `/stats` - Show agent statistics
- `/save [filename]` - Save conversation
- `/help` - Show this help
- `/exit` - Exit the application
        """
        self.console.print(Panel(Markdown(help_text), title="Help"))

    def _print_welcome(self) -> None:
        """Print welcome message"""
        welcome_text = """
╔═══════════════════════════════════╗
║    Cursor AI Agent v1.0           ║
║    Large Language Model           ║
╚═══════════════════════════════════╝
        """
        self.console.print(welcome_text)
        self.console.print("[cyan]Type /help for available commands[/cyan]\n")

    def _print_goodbye(self) -> None:
        """Print goodbye message"""
        self.console.print("\n[yellow]Goodbye![/yellow]")
