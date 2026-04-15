import os
import time

import questionary
from questionary import Style
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

from .cameras import (
    CAMERA_MAPPING_FILE,
    list_cameras,
    load_mapping,
    preview_camera,
    save_mapping,
)
from .detect import (
    DEFAULT_WEIGHTS,
    list_available_models,
    resolve_weights,
    run_detection_loop,
)
from .settings import (
    SETTINGS_FILE,
    get_conf_threshold,
    get_model_name,
    set_conf_threshold,
    set_model_name,
)

GLYPH = "◆"

console = Console()

MENU_STYLE = Style([
    ("qmark", "fg:#00ffff bold"),
    ("question", "bold"),
    ("pointer", "fg:#ff00ff bold"),
    ("highlighted", "fg:#ff00ff bold"),
    ("selected", "fg:#00ff00"),
])

session_conf = get_conf_threshold()
session_model = get_model_name()
BACK = "__back__"


def _boot_sequence() -> int:
    console.print()
    with console.status("[cyan]waking up edge-vision-lab…[/cyan]", spinner="dots"):
        cameras = list_cameras()
    n = len(cameras)
    console.print(
        f"  [green]✓[/green] probing cameras        [dim]→[/dim] {n} detected"
    )
    time.sleep(0.12)
    active_weights = resolve_weights(session_model)
    if active_weights.exists():
        size_mb = active_weights.stat().st_size / (1024 * 1024)
        console.print(
            f"  [green]✓[/green] loading model          "
            f"[dim]→[/dim] {active_weights.stem} · {size_mb:.1f}M"
        )
    else:
        console.print(
            f"  [red]✗[/red] model weights missing  "
            f"[dim]→[/dim] {active_weights.name}"
        )
    time.sleep(0.12)
    console.print(
        f"  [green]✓[/green] session ready          "
        f"[dim]→[/dim] conf {session_conf:.2f}"
    )
    console.print()
    return n


def _render_banner() -> None:
    console.print(f" [cyan]{GLYPH}[/cyan]")
    console.print(f" [cyan]{GLYPH}[/cyan]  [bold magenta]edge-vision-lab[/bold magenta]")
    console.print(
        f" [cyan]{GLYPH}[/cyan]  "
        "[dim]computer vision playground · home security in progress[/dim]"
    )
    console.print(f" [cyan]{GLYPH}[/cyan]")
    console.print()


def _render_statusline(n_cameras: int) -> None:
    active = resolve_weights(session_model)
    model = active.stem if active.exists() else "missing"
    stats = (
        f"cameras: {n_cameras} online  ·  "
        f"model: {model}  ·  "
        f"conf: {session_conf:.2f}"
    )
    console.print()
    console.print(Rule(f"[dim]{stats}[/dim]", style="cyan", align="center"))
    console.print()


def _rule() -> None:
    console.print()
    console.print(Rule(f"[bold cyan]{GLYPH}[/bold cyan]", style="cyan", align="center"))
    console.print()


def _render_camera_table(cameras: list[tuple[int, int, int, str]]) -> None:
    table = Table(
        title="[bold]Available cameras[/bold]",
        border_style="cyan",
        header_style="bold cyan",
    )
    table.add_column("index", justify="center", style="bold magenta")
    table.add_column("name", style="white")
    table.add_column("resolution", justify="center")
    table.add_column("status", justify="center", style="green")
    for index, width, height, name in cameras:
        table.add_row(str(index), name or "?", f"{width}×{height}", "✓ available")
    console.print(table)
    console.print()


def _pick_camera(cameras: list[tuple[int, int, int, str]]) -> int | str | None:
    choices = [
        questionary.Choice(f"index {i}  ·  {name or '?'}  ·  {w}×{h}", value=i)
        for i, w, h, name in cameras
    ]
    choices.append(questionary.Choice("← back", value=BACK))
    return questionary.select(
        "which camera?",
        choices=choices,
        style=MENU_STYLE,
    ).unsafe_ask()


def _action_detect() -> None:
    with console.status("[cyan]scanning cameras…[/cyan]", spinner="dots"):
        cameras = list_cameras()
    if not cameras:
        console.print("[bold red]no cameras found[/bold red]")
        return
    mapping = load_mapping()
    unnamed = [i for i, _, _, _ in cameras if i not in mapping]
    if unnamed:
        console.print(
            f"[yellow]heads up:[/yellow] "
            f"{len(unnamed)} camera(s) still unnamed — "
            "run [bold]identify cameras[/bold] first if you want proper labels."
        )
    _render_camera_table(cameras)
    index = _pick_camera(cameras)
    if index is None or index == BACK:
        return
    weights = resolve_weights(session_model)
    console.print(
        f"[green]▶ starting detection on camera {index}[/green] "
        f"[dim](model: {weights.stem}, conf ≥ {session_conf}, "
        f"press Q or ESC to return)[/dim]"
    )
    run_detection_loop(index, conf=session_conf, weights=weights)


def _action_identify() -> None:
    with console.status("[cyan]scanning cameras…[/cyan]", spinner="dots"):
        cameras = list_cameras()
    if not cameras:
        console.print("[bold red]no cameras found[/bold red]")
        return
    _render_camera_table(cameras)
    existing = load_mapping()
    console.print(f"[dim]mapping file: {CAMERA_MAPPING_FILE}[/dim]")
    if existing:
        pretty = ", ".join(f"{i}={name!r}" for i, name in sorted(existing.items()))
        console.print(f"[dim]current names: {pretty}[/dim]")
    console.print(
        "[dim]"
        "I'll show a 3-second preview of each camera with its index on screen.\n"
        "After each preview, type a name (leave blank to skip that one).\n"
        "Names are saved after each camera, so Ctrl+C keeps whatever is done."
        "[/dim]"
    )
    mapping = dict(existing)
    try:
        for index, _, _, _ in cameras:
            console.print(f"[cyan]▶ previewing camera {index}…[/cyan]")
            preview_camera(index)
            current = mapping.get(index)
            label = (
                f"name for camera {index} (current: {current}):"
                if current
                else f"name for camera {index}:"
            )
            name = questionary.text(label, style=MENU_STYLE).unsafe_ask()
            if name is None:
                break
            name = name.strip()
            if not name:
                if current:
                    console.print(f"[dim]kept existing: {current!r}[/dim]")
                continue
            mapping[index] = name
            save_mapping(mapping)
            console.print(f"[green]✓ saved '{name}' for camera {index}[/green]")
    except KeyboardInterrupt:
        pass
    if mapping:
        console.print(
            f"[green]mapping saved to[/green] [cyan]{CAMERA_MAPPING_FILE}[/cyan]"
        )
    else:
        console.print("[dim]no names provided, nothing saved[/dim]")


def _action_settings() -> None:
    global session_conf, session_model
    table = Table(
        title="[bold]Settings[/bold]",
        border_style="cyan",
        header_style="bold cyan",
    )
    table.add_column("key", style="bold")
    table.add_column("current", justify="center", style="green")
    table.add_column("range", justify="center", style="dim")
    table.add_row("confidence threshold", f"{session_conf:.2f}", "0.00 – 1.00")
    table.add_row("model", session_model, "models/*.pt")
    console.print(table)

    what = questionary.select(
        "change what?",
        choices=[
            questionary.Choice("confidence threshold", value="conf"),
            questionary.Choice("model", value="model"),
            questionary.Choice("← back", value=BACK),
        ],
        style=MENU_STYLE,
    ).unsafe_ask()

    if what is None or what == BACK:
        return

    if what == "conf":
        answer = questionary.text(
            "new value (0.00 – 1.00):",
            default=f"{session_conf:.2f}",
            style=MENU_STYLE,
        ).unsafe_ask()
        if answer is None:
            return
        try:
            value = float(answer)
        except ValueError:
            console.print("[red]not a number, keeping current value[/red]")
            return
        if not 0.0 <= value <= 1.0:
            console.print("[red]out of range, keeping current value[/red]")
            return
        session_conf = value
        set_conf_threshold(session_conf)
        console.print(
            f"[green]✓ confidence threshold set to {session_conf:.2f}[/green] "
            f"[dim](saved to {SETTINGS_FILE})[/dim]"
        )
        return

    if what == "model":
        models = list_available_models()
        if not models:
            console.print("[red]no .pt files in models/[/red]")
            return
        choice = questionary.select(
            "pick model:",
            choices=[
                questionary.Choice(
                    f"{p.name}  ·  {p.stat().st_size / (1024*1024):.1f}M",
                    value=p.name,
                )
                for p in models
            ] + [questionary.Choice("← back", value=BACK)],
            style=MENU_STYLE,
        ).unsafe_ask()
        if choice is None or choice == BACK:
            return
        session_model = choice
        set_model_name(session_model)
        console.print(
            f"[green]✓ model set to {session_model}[/green] "
            f"[dim](saved to {SETTINGS_FILE})[/dim]"
        )


ACTIONS = {
    "live object detection": _action_detect,
    "identify cameras": _action_identify,
    "settings": _action_settings,
}


DEBUG_ENV = "EDGE_VISION_LAB_DEBUG"


def main() -> None:
    try:
        n_cameras = _boot_sequence()
        _render_banner()
        while True:
            _render_statusline(n_cameras)
            choice = questionary.select(
                "what do you want to do?",
                choices=[*ACTIONS.keys(), "quit"],
                style=MENU_STYLE,
            ).unsafe_ask()
            if choice is None or choice == "quit":
                break
            _rule()
            try:
                ACTIONS[choice]()
            except KeyboardInterrupt:
                console.print()
                console.print(" [yellow]⎋ interrupted — back to menu[/yellow]")
            except Exception as exc:
                if os.environ.get(DEBUG_ENV):
                    raise
                console.print()
                console.print(f" [red]✗ error:[/red] {exc}")
                console.print(
                    f" [dim]set {DEBUG_ENV}=1 for full traceback[/dim]"
                )
    except KeyboardInterrupt:
        pass
    console.print()
    console.print(
        f" [cyan]{GLYPH}[/cyan]  [dim]vision offline. see you soon.[/dim]"
    )
    console.print()


if __name__ == "__main__":
    main()
